"""Train forecasting models on generated trajectories.

Planned models:
    - persistence / linear baseline
    - LSTM (PyTorch)

Planned interface:
    python -m src.train --data data/double_pendulum_seed0.npz --model lstm --seed 0

To do:
    - build windowed (input window -> next step) samples from train_idx / val_idx only
    - fit normalization statistics on the training split only
    - train with early stopping on the validation split
    - save model weights and the config used to results/
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Training is not implemented yet.")


if __name__ == "__main__":
    main()
