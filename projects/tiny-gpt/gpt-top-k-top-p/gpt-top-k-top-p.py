import torch


def filter_logits(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """
    Returns next-token probabilities after temperature, top-k and top-p, renormalized to sum to 1.
    """
    # logits : (V,)
    logits = logits.to(torch.float32) / temperature
    V = logits.size(-1)
    if top_k > 0 and top_k <= V-1:
        top_k_values = torch.topk(logits, top_k, dim=-1).values
        threshold = top_k_values[ ..., -1:]
        logits = torch.where(logits >= threshold, logits, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if top_p <= 1.0 :
        sorted_probs, sorted_indexes = torch.sort(probs, dim =-1, descending= True, stable = True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        cum_before = cumsum - sorted_probs
        filtered_sorted_probs = torch.where(cum_before <= top_p, sorted_probs, 0.0)
        probs = sorted_probs.scatter(dim=-1, index=sorted_indexes, src=filtered_sorted_probs)
    probs = probs/probs.sum(dim=-1, keepdim = True)
    return probs