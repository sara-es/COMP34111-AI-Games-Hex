import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import HexNet
from .dataset import create_dataloaders


def calculate_loss(model, states, target_policies, target_values):
    """
    Run the CNN and calculate policy + value losses.

    states:          (B, 3, 11, 11)
    target_policies: (B, 121)
    target_values:   (B, 1)
    """
    policy_logits, values = model(states)

    # Exclude occupied cells from the move probabilities.
    occupied = (states[:, 0] + states[:, 1] > 0)
    occupied = occupied.flatten(start_dim=1)

    masked_logits = policy_logits.masked_fill(occupied, -1e9)

    # Match the MCTS visit-count distribution.
    log_probs = F.log_softmax(masked_logits, dim=1)

    policy_loss = -(target_policies * log_probs).sum(dim=1).mean()

    # Predict the eventual result of the game.
    value_loss = F.mse_loss(values, target_values)

    total_loss = policy_loss + value_loss

    # Metrics for monitoring learning.
    with torch.no_grad():
        predicted_moves = masked_logits.argmax(dim=1)
        target_moves = target_policies.argmax(dim=1)

        policy_accuracy = (predicted_moves == target_moves).float().mean()

        value_accuracy = ((values >= 0) == (target_values >= 0)).float().mean()

    return total_loss, {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "policy_accuracy": policy_accuracy.item(),
        "value_accuracy": value_accuracy.item(),
    }


def run_epoch(model, loader, device, optimizer=None):
    """
    Run one training or validation epoch.

    An optimiser means training (update weights).
    No optimiser means validation (do not update).
    """
    training = optimizer is not None
    model.train(training)

    totals = {
        "loss": 0.0,
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "policy_accuracy": 0.0,
        "value_accuracy": 0.0,
    }

    num_examples = 0

    with torch.set_grad_enabled(training):
        for states, policies, values in loader:
            states = states.to(device)
            policies = policies.to(device)
            values = values.to(device)

            if training:
                optimizer.zero_grad()

            loss, metrics = calculate_loss(
                model, states, policies, values
            )

            if training:
                loss.backward()
                optimizer.step()

            # Weight by batch size for correct epoch averages.
            batch_size = states.size(0)
            num_examples += batch_size

            totals["loss"] += loss.item() * batch_size

            for name, value in metrics.items():
                totals[name] += value * batch_size

    if num_examples == 0:
        raise ValueError("Dataset is empty")

    return {
        name: total / num_examples
        for name, total in totals.items()
    }


def save_checkpoint(model, path, epoch, val_loss):
    """Save model weights and architecture configuration."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "epoch": epoch,
        "val_loss": val_loss,
        "model_config": {
            "board_size": model.board_size,
            "input_channels": 3,
            "channels": 64,
            "num_blocks": 6,
        },
        "model_state_dict": model.state_dict(),
    }, path)


def train(data_path, checkpoint_path, epochs=50, batch_size=128, learning_rate=0.001, weight_decay=0.0001, patience=7):
    """Train HexNet on MCTS self-play data."""

    # Reproducible starting weights and data order.
    torch.manual_seed(42)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # Load and split MCTS training records.
    train_loader, val_loader, _ = create_dataloaders(data_path, batch_size=batch_size, seed=42)

    # Create the neural network.
    model = HexNet(board_size=11, input_channels=3, channels=64, num_blocks=6).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer)

        val_metrics = run_epoch(model, val_loader, device)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train: {train_metrics['loss']:.4f} | "
            f"Val: {val_metrics['loss']:.4f} | "
            f"Policy acc: {val_metrics['policy_accuracy']:.2%} | "
            f"Value acc: {val_metrics['value_accuracy']:.2%}"
        )

        # Keep the weights with the best validation loss.
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            epochs_without_improvement = 0

            save_checkpoint( model, checkpoint_path, epoch, best_val_loss)
            print("  Saved best checkpoint")

        else:
            epochs_without_improvement += 1

        # Stop if validation performance stops improving.
        if epochs_without_improvement >= patience:
            print("Early stopping triggered")
            break

    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--output",
        default="agents/Group018/ml/checkpoints/best.pt",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()

    train(data_path=args.data, checkpoint_path=args.output, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)