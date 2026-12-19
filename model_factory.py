"""Model entry point. New architectures live in models/<backbone>.py."""

from importlib import import_module

import torch
from torch import nn
from torchvision import models as tv

from models.heads import Grader

BACKBONES = {
    "resnet18": "fc",
    "resnet50": "fc",
    "efficientnet_b0": "classifier",
    "efficientnet_b2": "classifier",
    "efficientnet_b3": "classifier",
    "convnext_tiny": "classifier.2",
    "convnext_small": "classifier.2",
}


def torchvision_backbone(name, weights, **kwargs):
    init = tv.get_model_weights(name).DEFAULT if weights == "imagenet" else None
    model = tv.get_model(name, weights=init, **kwargs)
    if weights not in ("none", "imagenet"):
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    # Keep ConvNeXt's LayerNorm/flatten. Drop EfficientNet's original dropout.
    path = BACKBONES[name]
    projection = model.get_submodule(path)
    dim = (projection[-1] if isinstance(projection, nn.Sequential) else projection).in_features
    parent, _, attr = path.rpartition(".")
    setattr(model.get_submodule(parent), attr, nn.Identity())
    return model, dim


def build_model(cfg, prior=(0.8, 0.6, 0.4, 0.2), *, initialize=True):
    """Return an nn.Module with .backbone and dict outputs (ce and/or coral logits)."""
    weights = cfg.weights if initialize else "none"
    if cfg.backbone in BACKBONES:
        body, dim = torchvision_backbone(cfg.backbone, weights, **cfg.model_kwargs)
    else:
        plugin = import_module(f"models.{cfg.backbone}")
        if hasattr(plugin, "build_model"):
            return plugin.build_model(cfg, prior, weights)
        body, dim = plugin.build_backbone(weights, **cfg.model_kwargs)
    return Grader(body, dim, cfg, prior)
