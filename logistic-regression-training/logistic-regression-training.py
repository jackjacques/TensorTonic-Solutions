import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    X = np.asarray(X, dtype = float)
    y = np.asarray(y, dtype = float)
    w = np.zeros(X.shape[1])
    b = 0.0
    p = _sigmoid(X @ w + b)
    for s in range(steps):
        p = _sigmoid(X @ w + b)
        DL = 1/len(X) * X.T @(p-y)
        w -= lr*DL
        DB = np.mean(p-y)
        b -= lr * DB
    return (w, float(b))
    