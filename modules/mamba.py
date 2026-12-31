import torch
from torch import nn


class MambaTextEncoder(nn.Module):
    def __init__(self, source, random_init=False):
        super().__init__()
        from transformers import MambaConfig, MambaModel
        config = MambaConfig.from_pretrained(source)
        if (config.num_hidden_layers, config.hidden_size) != (24, 768):
            raise ValueError("Expected Mamba with 24 layers and width 768")
        self.backbone = (MambaModel(config) if random_init else
                         MambaModel.from_pretrained(source, config=config))
        self.projection = nn.Linear(768, 512, bias=False)

    def forward(self, ids, mask):
        # Causal model, right padding only. Never include padding in Eq. 2.
        states = self.backbone(input_ids=ids, use_cache=False).last_hidden_state
        pooled = (states.float() * mask.unsqueeze(-1)).sum(1)
        return self.projection(pooled / mask.sum(1, keepdim=True).clamp_min(1))
