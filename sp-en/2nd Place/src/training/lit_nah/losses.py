"""Deterministic label-smoothed token loss, equivalent to PyTorch cross_entropy."""
import torch

def label_smoothed_cross_entropy(logits, targets, smoothing=0.1):
    if not 0 <= smoothing <= 1: raise ValueError("invalid label smoothing")
    if logits.shape[:-1] != targets.shape: raise ValueError("incompatible logits and target shapes")
    valid = targets != -100
    if not valid.any(): raise ValueError("batch has no supervised tokens")
    logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    picked = logp.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    losses = -(1.0 - smoothing) * picked - smoothing * logp.mean(dim=-1)
    return losses[valid].mean()
