import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    # Write code here
    center = size // 2
    sum = 0
    kernel = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(size):
            x = i - center
            y = j - center
            kernel[i][j] = math.exp(-(x**2 + y**2)/(2*sigma**2))
            sum += kernel[i][j]
    return [[v / sum for v in row] for row in kernel]