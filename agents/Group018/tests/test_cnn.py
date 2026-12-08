
import numpy as np
import pytest
import torch

from agents.Group018.ml.model import HexNet
from agents.Group018.ml.encoding import (encode_board, legal_move_mask, rotate_180)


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