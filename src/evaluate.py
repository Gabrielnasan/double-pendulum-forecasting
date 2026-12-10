"""Evaluate trained models on the held-out test trajectories.

Planned metrics:
    - one-step MSE
    - valid prediction horizon: time until the autoregressive rollout error
      exceeds a fixed threshold

Planned output: one CSV row per (model, seed) in results/, aggregated as mean ± std.

To do:
    - load test_idx trajectories only
    - one-step and autoregressive rollout evaluation
    - write results/metrics.csv and plots
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Evaluation is not implemented yet.")


if __name__ == "__main__":
    main()
