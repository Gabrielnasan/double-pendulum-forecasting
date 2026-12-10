"""Generate synthetic double-pendulum trajectories with a fixed-step RK4 integrator.

State per time step: (theta1, theta2, omega1, omega2), angles in radians measured
from the downward vertical, angular velocities in rad/s.

Trajectories are split into train/validation/test *by trajectory* (never by time
step), so no test trajectory shares an initial condition with training data.

Usage:
    python -m src.generate --seed 0
    python -m src.generate --n-traj 300 --steps 2000 --dt 0.01 --seed 1
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PendulumParams:
    m1: float = 1.0  # kg
    m2: float = 1.0  # kg
    l1: float = 1.0  # m
    l2: float = 1.0  # m
    g: float = 9.81  # m/s^2


def derivatives(state: np.ndarray, p: PendulumParams) -> np.ndarray:
    """Time derivative of the state. Works on arrays of shape (..., 4)."""
    t1, t2, w1, w2 = np.moveaxis(state, -1, 0)
    delta = t1 - t2
    den = 2 * p.m1 + p.m2 - p.m2 * np.cos(2 * delta)

    a1 = (
        -p.g * (2 * p.m1 + p.m2) * np.sin(t1)
        - p.m2 * p.g * np.sin(t1 - 2 * t2)
        - 2 * np.sin(delta) * p.m2 * (w2**2 * p.l2 + w1**2 * p.l1 * np.cos(delta))
    ) / (p.l1 * den)

    a2 = (
        2
        * np.sin(delta)
        * (
            w1**2 * p.l1 * (p.m1 + p.m2)
            + p.g * (p.m1 + p.m2) * np.cos(t1)
            + w2**2 * p.l2 * p.m2 * np.cos(delta)
        )
    ) / (p.l2 * den)

    return np.stack([w1, w2, a1, a2], axis=-1)


def rk4_step(state: np.ndarray, dt: float, p: PendulumParams) -> np.ndarray:
    k1 = derivatives(state, p)
    k2 = derivatives(state + 0.5 * dt * k1, p)
    k3 = derivatives(state + 0.5 * dt * k2, p)
    k4 = derivatives(state + dt * k3, p)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(initial: np.ndarray, steps: int, dt: float, p: PendulumParams) -> np.ndarray:
    """Integrate a batch of initial conditions.

    initial: (n_traj, 4). Returns (n_traj, steps + 1, 4), including the initial state.
    """
    out = np.empty((initial.shape[0], steps + 1, 4), dtype=np.float64)
    out[:, 0] = initial
    state = initial.astype(np.float64)
    for i in range(1, steps + 1):
        state = rk4_step(state, dt, p)
        out[:, i] = state
    return out


def total_energy(state: np.ndarray, p: PendulumParams) -> np.ndarray:
    """Mechanical energy (J) for states of shape (..., 4). Used as a sanity check."""
    t1, t2, w1, w2 = np.moveaxis(state, -1, 0)
    kinetic = (
        0.5 * (p.m1 + p.m2) * p.l1**2 * w1**2
        + 0.5 * p.m2 * p.l2**2 * w2**2
        + p.m2 * p.l1 * p.l2 * w1 * w2 * np.cos(t1 - t2)
    )
    potential = -(p.m1 + p.m2) * p.g * p.l1 * np.cos(t1) - p.m2 * p.g * p.l2 * np.cos(t2)
    return kinetic + potential


def sample_initial_conditions(
    n: int, rng: np.random.Generator, max_angle: float, max_omega: float
) -> np.ndarray:
    angles = rng.uniform(-max_angle, max_angle, size=(n, 2))
    omegas = rng.uniform(-max_omega, max_omega, size=(n, 2))
    return np.concatenate([angles, omegas], axis=1)


def split_indices(
    n: int, rng: np.random.Generator, val_frac: float, test_frac: float
) -> dict[str, np.ndarray]:
    idx = rng.permutation(n)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    return {
        "test": np.sort(idx[:n_test]),
        "val": np.sort(idx[n_test : n_test + n_val]),
        "train": np.sort(idx[n_test + n_val :]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-traj", type=int, default=200)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--dt", type=float, default=0.01, help="seconds")
    parser.add_argument("--max-angle", type=float, default=np.pi / 2, help="rad")
    parser.add_argument("--max-omega", type=float, default=1.0, help="rad/s")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    params = PendulumParams()

    initial = sample_initial_conditions(args.n_traj, rng, args.max_angle, args.max_omega)
    trajectories = integrate(initial, args.steps, args.dt, params)
    splits = split_indices(args.n_traj, rng, args.val_frac, args.test_frac)

    energy = total_energy(trajectories, params)
    drift = np.abs(energy - energy[:, :1]).max(axis=1)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"double_pendulum_seed{args.seed}.npz"
    np.savez_compressed(
        path,
        trajectories=trajectories.astype(np.float32),
        dt=args.dt,
        **{f"{k}_idx": v for k, v in splits.items()},
    )
    meta = {
        "params": asdict(params),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "shape": list(trajectories.shape),
        "split_sizes": {k: int(v.size) for k, v in splits.items()},
        "max_energy_drift_J": float(drift.max()),
        "median_energy_drift_J": float(np.median(drift)),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    print(f"saved {path}  shape={trajectories.shape}  splits={meta['split_sizes']}")
    print(f"energy drift (J): median={meta['median_energy_drift_J']:.2e}  max={meta['max_energy_drift_J']:.2e}")


if __name__ == "__main__":
    main()
