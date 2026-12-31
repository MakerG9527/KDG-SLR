"""Run from the project root. See README.md for file formats and assumptions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from kdg import KDG, objective
from modules.Text_Prompt import encode_gallery
from protocol import Counts, descriptions, indices, records


class Videos(Dataset):
    def __init__(self, samples, config):
        from torchvision.transforms import Compose, Normalize, ToTensor
        self.samples = samples
        self.pattern = config["pattern"]
        self.bias = config["index_bias"]
        self.transform = Compose([ToTensor(), Normalize(
            (0.48145466, 0.4578275, 0.40821073),
            (0.26862954, 0.26130258, 0.27577711))])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image
        folder, length, y = self.samples[index]
        frames = []
        for i in indices(length):
            with Image.open(folder / self.pattern.format(i+self.bias)) as im:
                rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
                frames.append(self.transform(rgb))
        return torch.stack(frames), y


@torch.no_grad()
def evaluate(net, loader, bank, device):
    net.eval()
    ids, masks = bank
    gallery = torch.cat([net(None, x.to(device), m.to(device))
                         for x, m in zip(ids.split(64), masks.split(64))])
    counts = Counts()
    for frames, y in loader:
        scores = net(frames.to(device)) @ gallery.T
        top = scores.topk(min(5, len(gallery)), dim=1).indices
        counts.update(top.tolist(), y.tolist())
    return counts.report(len(loader.dataset))


def main(test=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--checkpoint", required=test)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf8"))
    torch.manual_seed(cfg["seed"])
    if cfg["encoder"] not in {"mamba", "clip77", "clip256"}:
        parser.error("Unknown encoder")
    if cfg["objective"] not in {"paired", "multi"}:
        parser.error("Unknown objective")
    texts = descriptions(cfg["labels"], cfg["field"])
    if len(texts) != cfg["classes"]:
        parser.error("Unexpected gallery size")
    occupied = set()
    splits = ["test"] if test else ["train", "val"]
    samples = {s: records(cfg[s], cfg["root"], len(texts), occupied) for s in splits}
    for split in ("train", "val", "test"):
        if split not in splits and Path(cfg[split]).is_file():
            records(cfg[split], cfg["root"], len(texts), occupied)
    hashes = {s: hashlib.sha256(Path(cfg[s]).read_bytes()).hexdigest()
              for s in ["labels", *splits]}
    print("Manifest SHA256", hashes, "samples", {s: len(x) for s, x in samples.items()})
    loaders = {s: DataLoader(Videos(samples[s], cfg),
                             batch_size=cfg["batch"] if s == "train" else cfg.get("eval_batch", 8),
                             shuffle=s == "train", num_workers=cfg["workers"],
                             drop_last=False, pin_memory=torch.cuda.is_available())
               for s in splits}
    plan = cfg["stages"]
    if not test:
        names = [s for s, _ in plan]
        if names not in (["align", "adapt"], ["joint"], ["align"], ["adapt"], ["transfer"]):
            parser.error("Invalid stage sequence")
        if any(n < 1 for _, n in plan):
            parser.error("Epochs must be positive")
        if bool(args.checkpoint) != (names[0] in {"transfer", "adapt"}):
            parser.error("Supply --checkpoint only for transfer or standalone adapt")
        out = Path(cfg["output"])
        out.mkdir(parents=True, exist_ok=False)
        (out / "run.json").write_text(json.dumps(dict(config=cfg, hashes=hashes,
            checkpoint=args.checkpoint), indent=2), encoding="utf8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = encode_gallery(texts, cfg)
    model = KDG(cfg)
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if any(saved["config"][k] != cfg[k] for k in ("rank", "encoder", "mamba", "max_tokens")):
            parser.error("Checkpoint and encoder settings differ")
        if not test and names[0] == "adapt" and saved["stage"] != "align":
            parser.error("Standalone adaptation requires an alignment checkpoint")
        state = saved["model"]
        if not test and names[0] == "transfer" and cfg.get("reset_text", False):
            state.update({"text."+k: v for k,v in model.text.state_dict().items()})
        model.load_state_dict(state, strict=True)
        del state, saved
    model.to(device)
    net = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    if test:
        print(json.dumps(evaluate(net, loaders["test"], bank, device)))
        return
    print("Visual LoRA parameters", model.adapter_size)
    updates = 0
    total = sum(n for _, n in plan) * len(loaders["train"])
    for stage, epochs in plan:
        model.stage(stage, cfg["train_temporal_stage2"])
        params = [p for p in model.parameters() if p.requires_grad]
        print(stage, "trainable parameters", sum(p.numel() for p in params))
        opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=0.2)
        best = -1
        path = out / (stage + ".pt")
        for epoch in range(epochs):
            net.train()
            model.stage(stage, cfg["train_temporal_stage2"])
            loss_sum = repeated = seen = 0
            for video, labels in loaders["train"]:
                lr = cfg["lr"] * 0.5 * (1 + math.cos(math.pi * updates / total))
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                ids, mask = (x[labels] for x in bank)
                # Scatter from host memory so GPU 0 need not hold all 64-frame clips.
                v, t = net(video if isinstance(net, torch.nn.DataParallel) else video.to(device),
                           ids.to(device), mask.to(device))
                loss = objective(v, t, model.log_scale, labels.to(device),
                                 cfg["objective"] == "multi")
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite objective")
                loss.backward()
                opt.step()
                updates += 1
                loss_sum += loss.item() * len(labels)
                seen += len(labels)
                repeated += int(labels.unique().numel() < len(labels))
            metrics = evaluate(net, loaders["val"], bank, device)
            row = dict(stage=stage, epoch=epoch+1, updates=updates, lr=lr,
                       loss=loss_sum/seen, batches_with_repeats=repeated, **metrics)
            print(json.dumps(row), flush=True)
            with (out / "history.jsonl").open("a", encoding="utf8") as f:
                print(json.dumps(row), file=f)
            if metrics["top1"] > best:
                best = metrics["top1"]
                tmp = path.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(), config=cfg,
                                hashes=hashes, **row), tmp)
                tmp.replace(path)
        del opt
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])


if __name__ == "__main__":
    main()
