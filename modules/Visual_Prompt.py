"""Section 3.3: temporal positions, four 8-head blocks and mean pooling."""
import torch
from torch import nn


class Temporal(nn.Module):
    def __init__(self, frames=64, width=512):
        super().__init__()
        self.positions = nn.Parameter(torch.empty(1, frames, width))
        nn.init.normal_(self.positions, std=0.01)
        block = nn.TransformerEncoderLayer(width, 8, 4 * width, dropout=0.,
                                           activation="gelu", batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(block, 4, norm=nn.LayerNorm(width),
                                            enable_nested_tensor=False)
        for p in self.blocks.parameters():
            if p.ndim > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        if x.shape[1:] != self.positions.shape[1:]:
            raise ValueError("Temporal input must match configured frames and width")
        return self.blocks(x + self.positions).mean(1)
