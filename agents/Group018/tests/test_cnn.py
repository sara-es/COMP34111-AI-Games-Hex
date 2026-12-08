
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
import json

from agents.Group018.ml.model import HexNet
from agents.Group018.ml.encoding import (encode_board, legal_move_mask, rotate_180)
from agents.Group018.ml.dataset import (HexDataset, load_records, split_by_game, create_dataloaders)
from agents.Group018.ml.train import (calculate_loss, run_epoch, save_checkpoint)
from agents.Group018.ml import load, policy_prior
from src.Move import Move


@pytest.fixture
def model():
    net = HexNet()
    net.eval()
    return net


@pytest.fixture
def sample_board():
    cells = [0] * 121
    cells[2 * 11 + 3] = 1  # Red at (2, 3)
    cells[5 * 11 + 7] = 2  # Blue at (5, 7)
    return cells


class TestModel:

    def test_output_shapes(self, model):
        boards = torch.randn(4, 3, 11, 11)

        with torch.no_grad():
            policy, value = model(boards)

        assert policy.shape == (4, 121)
        assert value.shape == (4, 1)

    def test_value_range(self, model):
        boards = torch.randn(4, 3, 11, 11)

        with torch.no_grad():
            _, values = model(boards)

        assert torch.all(values >= -1)
        assert torch.all(values <= 1)

    def test_gradients(self, model):
        model.train()
        boards = torch.randn(4, 3, 11, 11)

        policy, value = model(boards)
        loss = policy.sum() + value.sum()
        loss.backward()

        assert model.input_layer[0].weight.grad is not None

    def test_single_position(self, model):
        board = torch.zeros(1, 3, 11, 11)

        with torch.no_grad():
            policy, value = model(board)

        assert policy.shape == (1, 121)
        assert value.shape == (1, 1)


class TestEncoding:

    def test_encoding_shape(self, sample_board):
        tensor = encode_board(sample_board, to_move=1)

        assert tensor.shape == (3, 11, 11)
        assert tensor.dtype == torch.float32

    def test_red_perspective(self, sample_board):
        tensor = encode_board(sample_board, to_move=1)

        assert tensor[0, 2, 3] == 1
        assert tensor[1, 5, 7] == 1
        assert torch.all(tensor[2] == 1)

    def test_blue_perspective(self, sample_board):
        tensor = encode_board(sample_board, to_move=2)

        assert tensor[0, 5, 7] == 1
        assert tensor[1, 2, 3] == 1
        assert torch.all(tensor[2] == 0)

    def test_legal_moves(self, sample_board):
        mask = legal_move_mask(sample_board)

        assert mask.shape == (121,)
        assert mask.dtype == torch.bool

        assert not mask[2 * 11 + 3]
        assert not mask[5 * 11 + 7]
        assert mask[0]

    def test_rotation(self, sample_board):
        rotated = rotate_180(sample_board)

        # (2, 3) -> (8, 7)
        assert rotated[8 * 11 + 7] == 1

        # (5, 7) -> (5, 3)
        assert rotated[5 * 11 + 3] == 2

    def test_rotation_preserves_policy_alignment(self, sample_board):
        visits = np.zeros(121)
        visits[2 * 11 + 4] = 100

        rotated_cells, rotated_visits = rotate_180(
            sample_board, visits
        )

        assert rotated_visits[8 * 11 + 6] == 100
        assert rotated_cells[8 * 11 + 7] == 1

    def test_double_rotation_restores_board(self, sample_board):
        rotated = rotate_180(sample_board)
        restored = rotate_180(rotated)

        assert np.array_equal(restored, sample_board)

    def test_invalid_player(self, sample_board):
        with pytest.raises(ValueError):
            encode_board(sample_board, to_move=3)

    def test_invalid_board_size(self):
        with pytest.raises(ValueError):
            encode_board([0] * 100, to_move=1)

    def test_invalid_cell_value(self):
        cells = [0] * 121
        cells[0] = 9

        with pytest.raises(ValueError):
            encode_board(cells, to_move=1)


class TestIntegration:

    def test_encoding_into_model(self, model, sample_board):
        board = encode_board(sample_board, to_move=1)

        # Add batch dimension: (3,11,11) -> (1,3,11,11)
        board = board.unsqueeze(0)

        with torch.no_grad():
            policy, value = model(board)

        assert policy.shape == (1, 121)
        assert value.shape == (1, 1)
        assert torch.isfinite(policy).all()
        assert torch.isfinite(value).all()


class TestDataset:

    @pytest.fixture
    def records(self):
        """Create mock MCTS records from 20 games."""
        records = []

        for game_id in range(20):
            for ply in range(5):
                cells = [0] * 121
                cells[0] = 1
                cells[1] = 2

                visits = [0] * 121
                visits[2] = 60
                visits[3] = 30
                visits[4] = 10

                records.append({
                    "game": game_id,
                    "ply": ply,
                    "size": 11,
                    "cells": cells,
                    "to_move": 1,
                    "visits": visits,
                    "move": 2,
                    "result": 1 if game_id % 2 == 0 else -1,
                    "budget_sec": 1.0,
                })

        return records

    def test_dataset_length(self, records):
        dataset = HexDataset(records)
        assert len(dataset) == 100

    def test_dataset_shapes(self, records):
        dataset = HexDataset(records)

        state, policy, value = dataset[0]

        assert state.shape == (3, 11, 11)
        assert policy.shape == (121,)
        assert value.shape == (1,)

        assert state.dtype == torch.float32
        assert policy.dtype == torch.float32
        assert value.dtype == torch.float32

    def test_policy_normalisation(self, records):
        dataset = HexDataset(records)
        _, policy, _ = dataset[0]

        assert torch.isclose(policy.sum(), torch.tensor(1.0))
        assert torch.isclose(policy[2], torch.tensor(0.6))
        assert torch.isclose(policy[3], torch.tensor(0.3))
        assert torch.isclose(policy[4], torch.tensor(0.1))

        assert policy[0] == 0
        assert policy[1] == 0

    def test_value_target(self, records):
        dataset = HexDataset(records)

        assert dataset[0][2].item() == 1
        assert dataset[5][2].item() == -1

    def test_split_by_game(self, records):
        train, val, test = split_by_game(records)

        def game_ids(dataset):
            return {r["game"] for r in dataset.records}

        train_ids = game_ids(train)
        val_ids = game_ids(val)
        test_ids = game_ids(test)

        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

        assert len(train) + len(val) + len(test) == 100

    def test_split_is_reproducible(self, records):
        split1 = split_by_game(records, seed=42)
        split2 = split_by_game(records, seed=42)

        for ds1, ds2 in zip(split1, split2):
            ids1 = [r["game"] for r in ds1.records]
            ids2 = [r["game"] for r in ds2.records]
            assert ids1 == ids2

    def test_jsonl_loading(self, records, tmp_path):
        path = tmp_path / "test.jsonl"

        with open(path, "w") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")

        loaded = load_records(path)

        assert len(loaded) == 100
        assert loaded[0]["cells"] == records[0]["cells"]

    def test_dataloader_batches(self, records, tmp_path):
        path = tmp_path / "test.jsonl"

        with open(path, "w") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")

        train_loader, _, _ = create_dataloaders(
            path, batch_size=8
        )

        states, policies, values = next(iter(train_loader))

        assert states.shape == (8, 3, 11, 11)
        assert policies.shape == (8, 121)
        assert values.shape == (8, 1)

    def test_rejects_zero_visits(self, records, tmp_path):
        records[0]["visits"] = [0] * 121
        path = tmp_path / "invalid.jsonl"

        with open(path, "w") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")

        with pytest.raises(ValueError):
            load_records(path)


class TestTraining:

    @pytest.fixture
    def training_data(self):
        # Small synthetic batch of valid-looking boards.
        states = torch.zeros(8, 3, 11, 11)

        # Each board has one Red and one Blue stone.
        states[:, 0, 0, 0] = 1
        states[:, 1, 0, 1] = 1
        states[:, 2] = 1

        # Policy targets choose an empty cell.
        policies = torch.zeros(8, 121)
        policies[:, 2] = 1.0

        # Four eventual wins and four losses.
        values = torch.tensor(
            [[1.0], [-1.0]] * 4
        )

        return states, policies, values

    def test_loss_is_finite(self, model, training_data):
        states, policies, values = training_data

        loss, metrics = calculate_loss(
            model, states, policies, values
        )

        assert torch.isfinite(loss)
        assert metrics["policy_loss"] >= 0
        assert metrics["value_loss"] >= 0

    def test_training_updates_weights(self, model, training_data):
        states, policies, values = training_data

        dataset = TensorDataset(states, policies, values)
        loader = DataLoader(dataset, batch_size=4)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.001
        )

        before = model.input_layer[0].weight.detach().clone()

        run_epoch(
            model, loader, torch.device("cpu"), optimizer
        )

        after = model.input_layer[0].weight.detach()

        assert not torch.equal(before, after)

    def test_validation_does_not_update_weights(
        self, model, training_data
    ):
        states, policies, values = training_data

        loader = DataLoader(
            TensorDataset(states, policies, values),
            batch_size=4,
        )

        before = model.input_layer[0].weight.detach().clone()

        metrics = run_epoch(
            model, loader, torch.device("cpu")
        )

        after = model.input_layer[0].weight.detach()

        assert torch.equal(before, after)
        assert metrics["loss"] >= 0

    def test_checkpoint_saving(self, model, tmp_path):
        path = tmp_path / "best.pt"

        save_checkpoint(
            model, path, epoch=3, val_loss=1.5
        )

        assert path.exists()

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        assert checkpoint["epoch"] == 3
        assert checkpoint["val_loss"] == 1.5

        restored = HexNet(**checkpoint["model_config"])
        restored.load_state_dict(
            checkpoint["model_state_dict"]
        )

        for original, loaded in zip(
            model.parameters(), restored.parameters()
        ):
            assert torch.equal(original, loaded)


class TestStudent:

    def test_uniform_policy(self):
        legal = [
            Move(0, 0),
            Move(1, 1),
            Move(2, 2),
        ]

        priors = policy_prior(None, legal)

        assert len(priors) == 3
        assert priors[(0, 0)] == pytest.approx(1 / 3)
        assert priors[(1, 1)] == pytest.approx(1 / 3)
        assert priors[(2, 2)] == pytest.approx(1 / 3)
        assert sum(priors.values()) == pytest.approx(1.0)

    def test_no_legal_moves(self):
        assert policy_prior(None, []) == {}

    def test_placeholder_loader(self):
        assert load("nonexistent.pt") is None