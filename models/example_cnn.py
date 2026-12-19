"""Small trainable example plugin. Use --backbone example_cnn --weights none."""

from torch import nn


def build_backbone(weights, width=32):
    if weights != "none":
        raise ValueError("example_cnn has no pretrained weights. Set weights to none.")
    body = nn.Sequential(
        nn.Conv2d(3, width, 5, stride=4, padding=2, bias=False),
        nn.BatchNorm2d(width),
        nn.SiLU(),
        nn.Conv2d(width, 2 * width, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(2 * width),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    return body, 2 * width
