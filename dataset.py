import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


class Retina(Dataset):
    def __init__(self, pixels, indices, targets=None):
        self.pixels = pixels
        self.indices = indices
        self.targets = targets
        self.augment = T.Compose(
            [
                T.RandomHorizontalFlip(),
                T.RandomRotation(12, interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(brightness=0.1),
            ]
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image = Image.fromarray(self.pixels[self.indices[i]])
        if self.targets is not None:
            return T.functional.pil_to_tensor(self.augment(image)), self.targets[i]
        return T.functional.pil_to_tensor(image)


def make_loader(cfg, device, pixels, indices, targets=None):
    return DataLoader(
        Retina(pixels, indices, targets),
        batch_size=cfg.batch_size,
        shuffle=targets is not None,
        generator=torch.Generator().manual_seed(cfg.seed),
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=targets is not None and cfg.workers > 0,
    )
