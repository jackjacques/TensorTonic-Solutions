def count_parameters(vocab_size: int, block_size: int, n_layer: int, n_embd: int, tie_weights: bool) -> dict:
    """
    Returns the number of learned numbers in each part of a GPT-2 style model, plus the total.
    """
    token_embedding = vocab_size * n_embd
    position_embedding = block_size * n_embd
    attention = (n_embd * 3 * n_embd + 3 * n_embd + n_embd * n_embd + n_embd) * n_layer
    mlp = (n_embd * 4 * n_embd + 4 * n_embd + 4 * n_embd * n_embd + n_embd) * n_layer 
    layer_norm = (2 * n_layer + 1) *( 2 * n_embd)
    if tie_weights:
        lm_head = 0
    else:
        lm_head = n_embd * vocab_size
    total = token_embedding + position_embedding + attention + mlp + layer_norm + lm_head
    return {
        "token_embedding": token_embedding,
        "position_embedding" : position_embedding,
        "attention" : attention,
        "mlp" : mlp,
        "layer_norm" : layer_norm,
        "lm_head" : lm_head,
        "total" : total,
    }
    