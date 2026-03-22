# S&P 500 7-Day Forecast — Autonomous Research Program

This is an experiment to autonomously improve an S&P 500 prediction algorithm.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `sp500-mar22`). The branch `sp500-research/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b sp500-research/<tag>` from current master.
3. **Read the in-scope files**:
   - `sp500_prepare.py` — data fetching, feature engineering, evaluation. Do not modify.
   - `sp500_train.py` — the file you modify. Models, hyperparameters, feature selection, ensembles.
4. **Verify data exists**: Run `uv run sp500_prepare.py` to ensure data is cached.
5. **Initialize results.tsv**: Create `sp500_results.tsv` with just the header row.
6. **Confirm and go**.

## What the model predicts

For each of the next 7 days from a given "day 0":
- **Direction**: will the close be higher or lower than the previous day? (up/down)
- **% change from day 0**: cumulative percentage change from day 0's close

## Experimentation

Each experiment runs `uv run sp500_train.py`. It fetches data, trains models, evaluates on the held-out test set (last 6 months), and prints metrics.

**What you CAN do:**
- Modify `sp500_train.py` — this is the only file you edit. Everything is fair game:
  - Model type (gradient boosting, random forest, neural net, ensemble, etc.)
  - Hyperparameters (learning rate, depth, estimators, etc.)
  - Feature selection or engineering (using features from sp500_prepare.py)
  - Training strategy (cross-validation, sample weighting, etc.)
  - Ensemble methods (stacking, blending, voting, etc.)
  - Any creative approach using the available packages (scikit-learn, torch, numpy, pandas)

**What you CANNOT do:**
- Modify `sp500_prepare.py`. It is read-only.
- Install new packages.
- Modify the evaluation function. `evaluate_forecast` in sp500_prepare.py is ground truth.
- Look at test data during training (no data leakage).

**The goal: maximize combined_score.** This is primarily directional accuracy minus a small penalty for % prediction error. Higher is better. Random baseline is ~0.50.

**Simplicity criterion**: All else being equal, simpler is better. A tiny improvement from ugly complexity isn't worth it. A simplification that maintains performance is a win.

## Output format

The script prints a summary:

```
---
combined_score:         0.523456
avg_direction_accuracy: 0.534567
avg_pct_mae:            1.1234
direction_accuracy_per_day:
  day_1: 0.5400
  day_2: 0.5300
  ...
---
```

Extract the key metric:
```
grep "^combined_score:" run.log
```

## Logging results

Log experiments to `sp500_results.tsv` (tab-separated):

```
commit	combined_score	direction_accuracy	status	description
```

1. git commit hash (short, 7 chars)
2. combined_score (e.g. 0.523456) — use 0.000000 for crashes
3. avg_direction_accuracy (e.g. 0.534567) — use 0.000000 for crashes
4. status: `keep`, `discard`, or `crash`
5. short description of what this experiment tried

## The experiment loop

LOOP FOREVER:

1. Look at git state and current results
2. Modify `sp500_train.py` with an experimental idea
3. git commit
4. Run: `uv run sp500_train.py > run.log 2>&1`
5. Read results: `grep "^combined_score:\|^avg_direction_accuracy:" run.log`
6. If grep is empty, it crashed. Run `tail -n 50 run.log` to debug.
7. Record in sp500_results.tsv (do not commit this file)
8. If combined_score improved: keep the commit (advance the branch)
9. If combined_score is equal or worse: `git reset --hard` to previous commit

**Ideas to try** (in rough priority order):
- Different model types: RandomForest, XGBoost-style, neural nets (torch)
- Feature selection: drop noisy features, add interaction features
- Ensemble: train multiple model types and combine predictions
- Sample weighting: weight recent data more heavily
- Cross-validation: use time-series CV for better hyperparameter tuning
- Different targets: predict log returns instead of raw %, predict volatility regimes
- Market regime detection: cluster historical periods, adapt strategy per regime
- Momentum/mean-reversion signals: different features for different forecast horizons
- Calendar effects: earnings season, FOMC meetings, options expiry

**NEVER STOP**: Once the loop begins, do NOT pause to ask the human. Run indefinitely until manually stopped.
