import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Two convolutional layers with a skip connection."""

    def __init__(self, channels: int):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # Skip connection
        out = out + residual

        return self.relu(out)


class HexNet(nn.Module):
    """ResNet with policy and value heads for 11x11 Hex."""

    def __init__(self, board_size: int = 11, input_channels: int = 3, channels: int = 64, num_blocks: int = 6):
        super().__init__()

        self.board_size = board_size

        # Initial convolution
        self.input_layer = nn.Sequential(
            nn.Conv2d(
                input_channels, channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # Shared residual backbone
        self.residual_blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_blocks)])

        # Policy head: one logit per board cell
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(2 * board_size * board_size,
                      board_size * board_size),
        )

        # Value head: one number in [-1, 1]
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(board_size * board_size, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        features = self.input_layer(x)
        features = self.residual_blocks(features)

        policy_logits = self.policy_head(features)
        value = self.value_head(features)

        return policy_logits, value