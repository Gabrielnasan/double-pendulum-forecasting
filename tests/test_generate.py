import numpy as np

from src.generate import PendulumParams, integrate, split_indices, total_energy


def test_energy_is_conserved():
    p = PendulumParams()
    initial = np.array([[np.pi / 2, np.pi / 3, 0.0, 0.5], [0.3, -0.2, 0.1, 0.0]])
    traj = integrate(initial, steps=2000, dt=0.01, p=p)
    energy = total_energy(traj, p)
    assert np.abs(energy - energy[:, :1]).max() < 1e-3


def test_splits_are_disjoint_and_complete():
    rng = np.random.default_rng(0)
    s = split_indices(100, rng, val_frac=0.15, test_frac=0.15)
    all_idx = np.concatenate([s["train"], s["val"], s["test"]])
    assert len(all_idx) == 100
    assert len(np.unique(all_idx)) == 100
