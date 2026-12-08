from agents.Group018.core import BoardState
from src.Move import Move


def load(weights_path: str) -> None:
    # To be implemented
    pass


def policy_prior(state: BoardState, legal: list[Move]) -> dict[tuple[int, int], float]:
    """
    Return uniform probabilities for all legal moves.
    """
    if not legal:
        return {} # Not yet implemented

    probability = 1.0 / len(legal)

    return { (move.x, move.y): probability for move in legal }