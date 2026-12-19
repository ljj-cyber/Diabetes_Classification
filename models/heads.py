import torch
from torch import nn
from torch.nn import functional as F


class CoralHead(nn.Module):
    """One score and four ordered cut points, initialized from train-only priors."""

    def __init__(self, dim, prior):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)
        bias = torch.logit(torch.as_tensor(prior, dtype=torch.float32), eps=1e-4)
        self.start = nn.Parameter(bias[:1].clone())
        gaps = (bias[:-1] - bias[1:]).clamp(min=1e-3)
        self.gaps = nn.Parameter(torch.expm1(gaps).log())

    def forward(self, x):
        offsets = torch.cat((self.start, self.start - F.softplus(self.gaps).cumsum(0)))
        return self.score(x) + offsets


class Grader(nn.Module):
    def __init__(self, backbone, dim, cfg, prior):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(cfg.dropout)
        self.heads = nn.ModuleDict()
        if cfg.head in ("ce", "dual"):
            self.heads["ce"] = nn.Linear(dim, 5)
        if cfg.head in ("coral", "dual"):
            self.heads["coral"] = CoralHead(dim, prior)

    def forward(self, images):
        features = self.dropout(self.backbone(images))
        return {key: layer(features) for key, layer in self.heads.items()}
