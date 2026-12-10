# double-pendulum-forecasting

Time-series forecasting on a chaotic system: synthetic double-pendulum trajectories,
a simple baseline and an LSTM, evaluated by one-step error and by how long an
autoregressive forecast stays accurate.

> **Status: work in progress.** Data generation is implemented and tested.
> Training and evaluation are not implemented yet; see the roadmap below.

## Why the double pendulum

Its equations are known exactly, so data can be generated with arbitrary precision,
yet small errors grow exponentially. That makes it a clean testbed for a question
that matters in forecasting: a model can have a low one-step error and still lose
the trajectory after a short horizon.

## Data

`src/generate.py` integrates the equations of motion with a fixed-step RK4 scheme.

- State: `(theta1, theta2, omega1, omega2)`, angles from the downward vertical (rad)
- Defaults: 200 trajectories, 2000 steps, `dt = 0.01 s`, unit masses and lengths, `g = 9.81`
- Initial angles drawn uniformly in `[-pi/2, pi/2]`, angular velocities in `[-1, 1] rad/s`
- Train / validation / test split **by trajectory** (70 / 15 / 15), so test trajectories
  never share an initial condition with training data
- Sanity check: total mechanical energy is logged per run; with the defaults the median
  drift over 20 s is about 2e-5 J

Output: `data/double_pendulum_seed<N>.npz` (trajectories and split indices) plus a
`.json` file with parameters, split sizes and energy drift.

## Usage

```bash
pip install -r requirements.txt
python -m src.generate --seed 0
python -m pytest
```

## Project structure

```
src/
  generate.py   # RK4 data generation + trajectory-level split
  train.py      # training (not implemented yet)
  evaluate.py   # evaluation (not implemented yet)
tests/
  test_generate.py
data/           # generated, not versioned
results/        # metrics and plots (to come)
```

## Roadmap

- [x] Synthetic data generation (RK4) with trajectory-level split
- [x] Energy-conservation test
- [ ] Baseline model (persistence / linear)
- [ ] LSTM in PyTorch, normalization fitted on the training split only
- [ ] Evaluation: one-step MSE and valid prediction horizon
- [ ] At least 3 seeds, results table (mean ± std) and plots

## License

MIT
