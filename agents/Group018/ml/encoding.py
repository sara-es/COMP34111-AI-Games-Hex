import numpy as np
import torch

BOARD_SIZE = 11
NUM_CELLS = BOARD_SIZE * BOARD_SIZE

EMPTY = 0
RED = 1
BLUE = 2


def encode_board(cells, to_move):
    """
    Convert an MCTS board into CNN input planes.

    Args:
        cells: 121 integers (0 empty, 1 Red, 2 Blue).
               Index convention: x * 11 + y.
        to_move: 1 (Red) or 2 (Blue).

    Returns:
        Float32 tensor with shape (3, 11, 11).
    """
    if to_move not in (RED, BLUE):
        raise ValueError("to_move must be 1 (Red) or 2 (Blue)")

    board = np.asarray(cells)

    if board.shape != (NUM_CELLS,):
        raise ValueError(f"Expected {NUM_CELLS} cells, got shape {board.shape}")

    if not np.isin(board, (EMPTY, RED, BLUE)).all():
        raise ValueError("Board contains invalid cell values")

    board = board.reshape(BOARD_SIZE, BOARD_SIZE)

    opponent = BLUE if to_move == RED else RED

    own_plane = (board == to_move).astype(np.float32)
    opponent_plane = (board == opponent).astype(np.float32)

    colour_plane = np.full((BOARD_SIZE, BOARD_SIZE), 1.0 if to_move == RED else 0.0, dtype=np.float32,)

    planes = np.stack([own_plane, opponent_plane, colour_plane], axis=0)

    return torch.from_numpy(planes)


def legal_move_mask(cells):
    """
    Return a boolean mask of the 121 playable cells.

    True = legal move (empty cell).
    False = occupied cell.
    """
    board = np.asarray(cells)

    if board.shape != (NUM_CELLS,):
        raise ValueError(f"Expected {NUM_CELLS} cells, got shape {board.shape}")

    if not np.isin(board, (EMPTY, RED, BLUE)).all():
        raise ValueError("Board contains invalid cell values")

    return torch.from_numpy((board == EMPTY).copy())


def rotate_180(cells, visits=None):
    """
    Rotate a board and its policy targets by 180 degrees.

    Compatible with the self-play JSONL data format.
    """
    board = np.asarray(cells)

    if board.shape != (NUM_CELLS,):
        raise ValueError("Invalid board shape")

    rotated_cells = board.reshape(BOARD_SIZE, BOARD_SIZE)[::-1, ::-1].copy().reshape(-1)

    if visits is None:
        return rotated_cells

    visit_array = np.asarray(visits)

    if visit_array.shape != (NUM_CELLS,):
        raise ValueError("Invalid visit-count shape")

    rotated_visits = visit_array.reshape(BOARD_SIZE, BOARD_SIZE)[::-1, ::-1].copy().reshape(-1)

    return rotated_cells, rotated_visits
