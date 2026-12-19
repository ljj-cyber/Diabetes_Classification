"""Convert grade distributions into P(Y > k) for training and decoding."""

from torch.nn import functional as F


def cumulative(q):
    return q[:, 1:].flip(1).cumsum(1).flip(1)


def loss_fn(outputs, q, cfg):
    ce = ordinal = None
    if cfg.head in ("ce", "dual"):
        ce = F.cross_entropy(outputs["ce"], q)
    if cfg.head in ("coral", "dual"):
        ordinal = F.binary_cross_entropy_with_logits(outputs["coral"], cumulative(q))
        if cfg.fold is not None and cfg.head == "coral":
            ordinal = ordinal * 4  # historical sum over thresholds
    if cfg.head == "dual":
        return cfg.ce_weight * ce + (1 - cfg.ce_weight) * ordinal
    return ce if cfg.head == "ce" else ordinal


def decode(outputs, fusion):
    """Return grade predictions and cumulative probabilities, including branch diagnostics."""
    probs, predictions = {}, {}
    if "ce" in outputs:
        logits = outputs["ce"]
        probs["ce"] = cumulative(logits.softmax(1))
        predictions["argmax"] = logits.argmax(1)
    if "coral" in outputs:
        probs["coral"] = outputs["coral"].sigmoid()
    for name, p in probs.items():
        predictions[name] = (p > 0.5).sum(1)
    if len(probs) == 2:
        p = fusion * probs["ce"] + (1 - fusion) * probs["coral"]
    else:
        p = next(iter(probs.values()))
    predictions["prediction"] = (p > 0.5).sum(1)
    return predictions, p
