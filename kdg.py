"""KDG-SLR model and contrastive objective (Eqs. 2-8). All adapters are present even in stage one."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from modules.Visual_Prompt import Temporal
from modules.mamba import MambaTextEncoder


class LowRank(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        out_dim, in_dim = weight.shape
        self.A = nn.Parameter(weight.new_empty(rank, in_dim))
        self.B = nn.Parameter(weight.new_zeros(out_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, weight):
        return weight + self.B @ self.A


def attach(visual, rank):
    # MultiheadAttention reads out_proj.weight directly, bypassing Linear.forward.
    blocks = visual.transformer.resblocks
    if len(blocks) != 12 or rank < 1:
        raise ValueError("Expected 12 visual blocks and positive rank")
    for block in blocks:
        for layer, key in [(block.attn, "in_proj_weight"),
                           (block.attn.out_proj, "weight"),
                           (block.mlp.c_fc, "weight"),
                           (block.mlp.c_proj, "weight")]:
            parametrize.register_parametrization(
                layer, key, LowRank(getattr(layer, key), rank))
    count = sum(p.numel() for m in visual.modules()
                if isinstance(m, LowRank) for p in m.parameters())
    if count != 192 * rank * 768:
        raise ValueError(f"Unexpected adapter size: {count}")
    return count


class ClipText(nn.Module):
    def __init__(self, base, length):
        super().__init__()
        self.embed = base.token_embedding
        self.blocks = base.transformer
        self.norm = base.ln_final
        self.proj = base.text_projection
        self.pos = base.positional_embedding
        if length != 77:
            self.pos = nn.Parameter(torch.empty(length, self.pos.shape[1]))
            nn.init.normal_(self.pos, std=0.01)
            for block in self.blocks.resblocks:
                block.attn_mask = torch.full((length, length), -torch.inf).triu_(1)

    def forward(self, ids, mask):
        x = self.embed(ids) + self.pos
        x = self.norm(self.blocks(x.transpose(0, 1)).transpose(0, 1))
        return x[torch.arange(len(ids), device=ids.device), mask.sum(1)-1] @ self.proj


class KDG(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        import clip
        base, _ = clip.load(cfg["clip"], device="cpu", jit=False)
        self.visual = base.visual.float()
        if self.visual.conv1.kernel_size != (16, 16):
            raise ValueError("Expected ViT-B/16")
        self.adapter_size = attach(self.visual, cfg["rank"])
        self.temporal = Temporal()
        self.text = (MambaTextEncoder(cfg["mamba"], cfg["random_init"])
                     if cfg["encoder"] == "mamba" else
                     ClipText(base, int(cfg["encoder"][4:])))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.chunk = cfg["frame_chunk"]
        self.adapting = False

    def stage(self, name, temporal_stage2=False):
        if name not in {"align", "adapt", "joint", "transfer"}:
            raise ValueError(name)
        self.requires_grad_(False)
        self.train()
        self.visual.eval()
        self.adapting = name in {"adapt", "joint"}
        for module in self.visual.modules():
            if isinstance(module, LowRank):
                module.requires_grad_(self.adapting)
        text = name != "adapt"
        temporal = text or temporal_stage2
        self.text.requires_grad_(text).train(text)
        self.temporal.requires_grad_(temporal).train(temporal)
        self.log_scale.requires_grad_(name in {"align", "joint"})
        if sum(p.numel() for p in self.visual.parameters() if p.requires_grad) != (
                self.adapter_size if self.adapting else 0):
            raise RuntimeError("Visual freeze policy violated")

    def forward(self, video=None, ids=None, mask=None):
        if video is None:
            return F.normalize(self.text(ids, mask).float(), dim=-1)
        b, t = video.shape[:2]
        features = []
        for x in video.flatten(0, 1).split(self.chunk):
            if self.training and self.adapting:
                features.append(checkpoint(self.visual, x, use_reentrant=False))
            else:
                features.append(self.visual(x))
        frames = torch.cat(features).reshape(b, t, -1)
        v = F.normalize(self.temporal(frames).float(), dim=-1)
        if ids is None:
            return v
        return v, F.normalize(self.text(ids, mask).float(), dim=-1)


def objective(v, t, scale, labels, multi=False):
    # Compute after gathering all GPUs, so negatives span the global batch.
    logits = scale.exp() * (v @ t.T)
    if multi:
        pairs = labels[:, None].eq(labels[None, :]).float()
        target = pairs / pairs.sum(1, keepdim=True)
    else:
        target = torch.arange(len(labels), device=labels.device)
    return (F.cross_entropy(logits, target) +
            F.cross_entropy(logits.T, target)) / 2
