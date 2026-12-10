import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    W = [weight.clone() for weight in weights]
    b = [i.clone() for i in biases]
    y = targets
    losses = []
    for step in range(steps):
        H = [inputs]
        for l in range(len(W)):
            H.append(torch.tanh(H[l] @ W[l].T + b[l]))
        p = H[-1].reshape(-1)
        loss = torch.sum((p - y) ** 2)
        losses.append(loss)
        dl = 2*(p - y)
        dl = dl.reshape(-1, 1)
        for l in range(len(W) - 1, -1, -1):
            dz = dl* (1-H[l+1]**2)
            dw = dz.T @ H[l]
            db = dz.sum(dim=0)
            dl = dz @ W[l]
            W[l] -= learning_rate * dw
            b[l] -= learning_rate * db
    H = [inputs]
    for l in range(len(W)):
        H.append(torch.tanh(H[l] @ W[l].T + b[l]))
    p = H[-1].reshape(-1)
    loss = torch.sum((p - y) ** 2)
        
    return (p, loss, W, b, losses)