import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .encoding import encode_board, legal_move_mask

BOARD_SIZE = 11
NUM_CELLS = BOARD_SIZE * BOARD_SIZE


class HexDataset(Dataset):
    """PyTorch dataset for MCTS self-play records."""

    def __init__(self, records):
        self.records = list(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        # CNN input
        state = encode_board(record["cells"], record["to_move"])

        # Policy target: normalised MCTS visits
        visits = np.asarray(record["visits"], dtype=np.float32)

        total = visits.sum()
        policy = torch.from_numpy(visits / total)

        # Value target: eventual game result
        value = torch.tensor([record["result"]], dtype=torch.float32)

        return state, policy, value


def load_records(path):
    """Read and validate a JSONL self-play dataset."""
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("size") != BOARD_SIZE:
                raise ValueError(f"Line {line_number}: expected 11x11 board")

            if record.get("to_move") not in (1, 2):
                raise ValueError(f"Line {line_number}: invalid player")

            if record.get("result") not in (-1, 1):
                raise ValueError(f"Line {line_number}: invalid result")

            cells = record["cells"]
            visits = np.asarray(record["visits"])

            # Validate using existing encoder
            encode_board(cells, record["to_move"])

            if visits.shape != (NUM_CELLS,):
                raise ValueError(f"Line {line_number}: invalid visits shape")

            if not np.isfinite(visits).all():
                raise ValueError(f"Line {line_number}: non-finite visits")

            if (visits < 0).any() or visits.sum() <= 0:
                raise ValueError(f"Line {line_number}: invalid visit counts")

            # Occupied cells cannot have MCTS visits
            legal = legal_move_mask(cells).numpy()

            if (visits[~legal] != 0).any():
                raise ValueError(f"Line {line_number}: visits to occupied cells")

            if "game" not in record:
                raise ValueError(f"Line {line_number}: missing game ID")

            records.append(record)

    return records


def split_by_game(records, train_fraction=0.8, val_fraction=0.1, seed=42):
    """Split entire games, avoiding position leakage."""
    if train_fraction <= 0 or val_fraction <= 0:
        raise ValueError("Fractions must be positive")

    if train_fraction + val_fraction >= 1:
        raise ValueError("Must leave room for the test set")

    games = defaultdict(list)

    for record in records:
        games[record["game"]].append(record)

    game_ids = list(games.keys())
    random.Random(seed).shuffle(game_ids)

    if len(game_ids) < 3:
        raise ValueError("Need at least 3 games to split")

    n = len(game_ids)
    n_train = max(1, int(n * train_fraction))
    n_val = max(1, int(n * val_fraction))

    if n_train + n_val >= n:
        n_train = n - n_val - 1

    train_ids = game_ids[:n_train]
    val_ids = game_ids[n_train:n_train + n_val]
    test_ids = game_ids[n_train + n_val:]

    def collect(ids):
        return [r for game_id in ids for r in games[game_id]]

    return (
        HexDataset(collect(train_ids)),
        HexDataset(collect(val_ids)),
        HexDataset(collect(test_ids)),
    )


def create_dataloaders(path, batch_size=128, seed=42):
    """Load data and create train/validation/test loaders."""
    records = load_records(path)

    train_set, val_set, test_set = split_by_game(records, seed=seed)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader