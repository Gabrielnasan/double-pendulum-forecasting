# double-pendulum-forecasting

Forecasting double-pendulum trajectories with a simple baseline and an LSTM. I measure
the one-step error and how long an autoregressive forecast stays close to the real
trajectory.

Status: work in progress. Data generation works and is tested; training and evaluation
come next (see the roadmap).

## Research paper

This repo is the public base for a paper I'm working on in my supervised research at
Ifes (Campus Colatina), about ML forecasting on the double pendulum. The paper's code
and data stay in a private repository until it's published. What's here is a simpler
version written from scratch, without the paper's experiments or results.

## Why the double pendulum

It's chaotic, but the equations are known, so I can generate as much exact data as I
need. Small errors grow fast, so a model with low one-step error can still lose the
trajectory after a few seconds. That gap is what I want to measure.

## Data

`src/generate.py` integrates the equations of motion with fixed-step RK4.

- State: `(theta1, theta2, omega1, omega2)`, angles from the downward vertical, in rad
- Defaults: 200 trajectories, 2000 steps, `dt = 0.01 s`, masses and lengths = 1, `g = 9.81`
- Initial angles uniform in `[-pi/2, pi/2]`, angular velocities in `[-1, 1] rad/s`
- 70/15/15 split by trajectory, not by time step, so test trajectories never show up in training
- Energy is checked on every run; with the defaults the median drift over 20 s is ~2e-5 J

Each run saves `data/double_pendulum_seed<N>.npz` (trajectories and split indices) and a
`.json` with the parameters, split sizes and energy drift.

## Usage

```bash
pip install -r requirements.txt
python -m src.generate --seed 0
python -m pytest
```

## Structure

```
src/
  generate.py   # RK4 data generation + split by trajectory
  train.py      # training (not done yet)
  evaluate.py   # evaluation (not done yet)
tests/
  test_generate.py
data/           # generated, not versioned
results/        # metrics and plots (later)
```

## Roadmap

- [x] Data generation (RK4) with split by trajectory
- [x] Energy conservation test
- [ ] Persistence / linear baseline
- [ ] LSTM in PyTorch, normalization fitted on the training split only
- [ ] Evaluation: one-step MSE and valid prediction horizon
- [ ] 3+ seeds, results table (mean ± std) and plots

## License

MIT
