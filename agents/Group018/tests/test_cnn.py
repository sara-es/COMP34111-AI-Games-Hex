
import pytest
import torch

from agents.Group018.ml.model import HexNet


@pytest.fixture
def model():
    net = HexNet()
    net.eval()
    return net


def test_output_shapes(model):
    # Batch of 4 board positions
    boards = torch.randn(4, 3, 11, 11)

    with torch.no_grad():
        policy, value = model(boards)

    assert policy.shape == (4, 121)
    assert value.shape == (4, 1)


def test_value_range(model):
    boards = torch.randn(4, 3, 11, 11)

    with torch.no_grad():
        _, values = model(boards)

    assert torch.all(values >= -1)
    assert torch.all(values <= 1)


def test_gradients(model):
    model.train()
    boards = torch.randn(4, 3, 11, 11)

    policy, value = model(boards)
    loss = policy.sum() + value.sum()
    loss.backward()

    assert model.input_layer[0].weight.grad is not None


def test_single_position(model):
    board = torch.zeros(1, 3, 11, 11)

    with torch.no_grad():
        policy, value = model(board)

    assert policy.shape == (1, 121)
    assert value.shape == (1, 1)