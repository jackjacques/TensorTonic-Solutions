import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    ([group], [liberties])
    """
    board = np.asarray(board, dtype = float)
    group = []
    liberties = []
    color = board[row][col]
    stack = [[row, col]]
    seen = [[row, col]]
    n = board.shape[0]
    while stack :
        r0, c0 = stack.pop()
        group.append([r0, c0])
        neigourghs = [[r0 - 1, c0], [r0, c0 -1], [r0, c0 +1], [r0 + 1, c0]]
        for r, c in neigourghs:
            if 0 <= r <n and 0 <= c <n:
                if board[r][c] == color and [r, c] not in seen :
                    seen.append([r, c])
                    stack.append([r, c])
                elif board[r][c] == 0 and [r, c] not in liberties :
                    liberties.append([r, c])
    return (sorted(group), sorted(liberties))    