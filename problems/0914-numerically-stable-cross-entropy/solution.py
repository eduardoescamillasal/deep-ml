import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    logits = logits - logits.max(dim=1, keepdims=True).values
    counts = logits.exp()
    probs = counts / counts.sum(axis=1, keepdims=True)
    loss = - probs[torch.arange(len(targets)), targets].log().mean()
    return loss
