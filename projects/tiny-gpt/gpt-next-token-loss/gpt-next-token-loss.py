import torch


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    max_logits = logits.max(dim = -1, keepdim=True).values
    shifted = logits - max_logits

    log_probs = shifted - torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))

    mask = targets != -1
    valid_log_probs = log_probs[mask]
    valid_targets = targets[mask]
    
    nll = - valid_log_probs[torch.arange(valid_targets.size(0)), valid_targets]

    return float(nll.mean().item())