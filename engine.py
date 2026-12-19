"""Device handling and optimization, independent of the chosen architecture."""

import torch
from torch import nn

from objectives import loss_fn


def make_optimizer(model, cfg):
    base = list(model.backbone.parameters())
    ids = {id(p) for p in base}
    head = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW(
        [{"params": base, "lr": cfg.lr}, {"params": head, "lr": cfg.head_lr}],
        weight_decay=cfg.weight_decay,
    )


class Engine:
    def __init__(self, model: nn.Module, device):
        self.model = model.to(device, memory_format=torch.channels_last)
        self.device = device
        self.amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    def forward(self, images):
        x = images.to(self.device, non_blocking=True, memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            result = self.model((x.float() / 255 - self.mean) / self.std)
        return {name: v.float() for name, v in result.items()}

    def train_epoch(self, loader, optimizer, cfg, epoch):
        self.model.train()
        total = torch.zeros((), device=self.device)
        for step, (images, y) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(self.forward(images), y.to(self.device, non_blocking=True), cfg)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(y)
            if step == 1 or step % 25 == 0:
                print(
                    f"epoch {epoch}/{cfg.epochs} step {step}/{len(loader)} loss {loss.item():.4f}",
                    flush=True,
                )
        return total.item() / len(loader.dataset)

    @torch.inference_mode()
    def predict(self, loader):
        self.model.eval()
        chunks = [self.forward(images) for images in loader]
        return {k: torch.cat([x[k] for x in chunks]).cpu() for k in chunks[0]}
