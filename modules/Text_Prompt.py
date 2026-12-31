"""Tokenize the selected field once, without substituting glosses."""
import torch


def encode_gallery(texts, cfg):
    if cfg["encoder"] == "mamba":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg["mamba"])
        tokenizer.padding_side = tokenizer.truncation_side = "right"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        limit = cfg["max_tokens"]
        sizes = [len(t) for t in tokenizer(texts, truncation=False)["input_ids"]]
        batch = tokenizer(texts, padding=True, truncation=True, max_length=limit,
                          return_tensors="pt")
        ids, mask = batch["input_ids"], batch["attention_mask"]
    else:
        from clip.clip import tokenize, _tokenizer
        limit = int(cfg["encoder"].removeprefix("clip"))
        sizes = [2 + len(_tokenizer.encode(t)) for t in texts]
        ids = tokenize(texts, context_length=limit)
        mask = torch.arange(limit)[None, :] < torch.tensor(sizes)[:, None]
    if min(sizes) < 1 or limit < 2:
        raise ValueError("Invalid token sequence or limit")
    print(dict(classes=len(texts), limit=limit, longest=max(sizes),
               mean_tokens=sum(sizes)/len(sizes),
               truncated=sum(n > limit for n in sizes),
               token_coverage=mask.sum().item()/sum(sizes)))
    return ids, mask
