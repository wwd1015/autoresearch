# How the Autoresearch System Works

A step-by-step guide using the S&P 500 forecasting project as a real example.

## What is Autoresearch?

Autoresearch is a system where an AI coding agent (like Claude Code) autonomously runs experiments to improve an algorithm. The human sets up the rules and the starting code, then the AI loops forever: modify code, run it, check if results improved, keep or revert, repeat. You can leave it running overnight and come back to a log of experiments and a better algorithm.

The original autoresearch was designed for training small language models. This guide documents how we adapted it for S&P 500 price prediction — but the pattern works for any optimization problem with a measurable metric.

## The Three Roles

```
 HUMAN                    AI AGENT                   LOCAL MACHINE
 (you)                    (Claude Code)              (your Mac/GPU)
 ─────                    ─────────────              ──────────────
 Writes the rules         Reads the rules            Runs the code
 Edits program.md         Edits train.py             Executes train.py
 Reviews results          Decides what to try        Returns metrics
 Can sleep                Never stops                Always available
```

There are three participants, and each has a distinct role:

1. **The human** writes `program.md` — the instructions that tell the AI what to do, what rules to follow, and what metric to optimize. The human also reviews results and can intervene at any time.

2. **The AI agent** (Claude Code) reads `program.md`, then autonomously experiments. It modifies the training script, runs experiments, evaluates results, and decides whether to keep or revert each change. It never stops unless the human tells it to.

3. **The local machine** executes the actual code. In the original autoresearch, this is GPU training of a neural network. In our S&P 500 case, it's running scikit-learn models on CPU.

## The Three Files

The system is deliberately simple — only three files matter:

### 1. `prepare.py` — The Fixed Infrastructure (nobody edits)

This file handles everything that should NOT change between experiments:

- **Data fetching**: Downloads S&P 500 prices, VIX, Treasury yields, Gold, Oil from Yahoo Finance
- **Feature engineering**: Builds 35 features (returns, moving averages, RSI, MACD, volatility, etc.)
- **Target construction**: Computes the 7-day direction and % change targets
- **Train/test split**: Last 6 months held out for testing (never touched during training)
- **Evaluation function**: `evaluate_forecast()` — the ground truth metric

Why is it read-only? Because if the agent could modify the evaluation, it might "cheat" by making the metric easier rather than making the model better. The evaluation must be a fixed goalpost.

### 2. `train.py` — The Experiment File (AI agent edits)

This is the only file the agent modifies. It contains:

- Model choice (RandomForest, GradientBoosting, neural net, etc.)
- Hyperparameters (number of trees, depth, learning rate, etc.)
- Training strategy (sample weighting, feature selection, ensembles, etc.)
- Any creative approach the agent wants to try

Everything is fair game. The agent can completely rewrite this file between experiments.

### 3. `program.md` — The Research Protocol (human edits)

This is the "brain" of the system — a markdown file that tells the AI agent:

- **What to optimize**: "maximize combined_score" (directional accuracy minus a penalty for % error)
- **What it can and cannot do**: "modify train.py only, don't touch prepare.py, don't install packages"
- **How to run experiments**: "run `uv run sp500_train.py > run.log 2>&1`, then grep results"
- **How to log results**: "append to results.tsv with commit hash, score, status, description"
- **The decision rule**: "if score improved, keep the commit; if not, git reset"
- **The loop**: "NEVER STOP — run indefinitely until manually interrupted"

The human iterates on `program.md` over time to refine the research strategy.

## The Experiment Loop

Here is exactly what happens during each experiment cycle:

```
┌─────────────────────────────────────────────────────────┐
│                    EXPERIMENT LOOP                       │
│                                                         │
│  1. CHECK STATE                                         │
│     └─ Look at git branch, current best score,          │
│        what's been tried before (results.tsv)           │
│                                                         │
│  2. FORM HYPOTHESIS                                     │
│     └─ "What if I try RandomForest instead of           │
│         GradientBoosting?"                              │
│                                                         │
│  3. MODIFY CODE                                         │
│     └─ Edit sp500_train.py with the change              │
│                                                         │
│  4. COMMIT                                              │
│     └─ git add + git commit (so we can revert cleanly)  │
│                                                         │
│  5. RUN EXPERIMENT                                      │
│     └─ uv run sp500_train.py > run.log 2>&1             │
│                                                         │
│  6. READ RESULTS                                        │
│     └─ grep "combined_score:" run.log                   │
│                                                         │
│  7. DECIDE                                              │
│     ├─ Score improved?   → KEEP (advance branch)        │
│     ├─ Score same/worse? → REVERT (git reset --hard)    │
│     └─ Crashed?          → Try to fix, or log & revert  │
│                                                         │
│  8. LOG                                                 │
│     └─ Append result to results.tsv                     │
│                                                         │
│  9. REPEAT (go to step 1)                               │
└─────────────────────────────────────────────────────────┘
```

## A Real Example: Experiment 1

Here's exactly what happened in our first experiment:

**Step 1 — Check state**: The baseline score is 0.5365 using GradientBoosting.

**Step 2 — Hypothesis**: RandomForest (bagging) might generalize better than GradientBoosting on noisy financial data.

**Step 3 — Modify code**: Changed the imports and model classes in `sp500_train.py`:
```python
# Before
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

# After
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
```

**Step 4 — Commit**:
```bash
git commit -m "Exp 1: switch to RandomForest (500 trees, depth 6)"
```

**Step 5 — Run**:
```bash
uv run sp500_train.py > run.log 2>&1
```

**Step 6 — Read results**:
```bash
grep "combined_score:" run.log
# combined_score: 0.545124
```

**Step 7 — Decide**: 0.5451 > 0.5365 → KEEP

**Step 8 — Log**:
```
5928dbc  0.545124  0.555300  keep  RandomForest 500 trees depth 6
```

**Step 9 — Repeat**: Move on to experiment 2.

## The Git Branch Strategy

```
master ─────────────────────────────────────────────
              \
               sp500-research/mar22 ────●────●────●──── (advancing)
                                        │    │    │
                                    baseline exp1 exp2
                                     keep   keep  keep

                                              ●──X (reverted)
                                              │
                                             exp3
                                            discard
```

- Each research run gets its own branch (e.g., `sp500-research/mar22`)
- Successful experiments advance the branch (new commits)
- Failed experiments are reverted (`git reset --hard HEAD~1`)
- `results.tsv` is untracked — it records ALL experiments (kept and discarded)
- The branch only contains the "winning" lineage of changes

## The Results Log

`results.tsv` is a tab-separated file that records every experiment:

```
commit   combined_score  direction_accuracy  status   description
10af452  0.536543        0.547235            keep     baseline: gradient boosting, 35 features
5928dbc  0.545124        0.555300            keep     RandomForest 500 trees depth 6
cbf1251  0.546062        0.556452            keep     exponential sample weighting decay=0.999
70ca95c  0.538863        0.549539            discard  ensemble RF+GB probability averaging
211dcb9  0.547229        0.557604            keep     800 trees max_features=log2
71cfae4  0.528983        0.539171            discard  PyTorch MLP 128h x 3 layers dropout 0.3
```

This log is critical because:
- The agent reads it to know what has already been tried
- The human reads it to understand what worked and what didn't
- Discarded experiments are just as valuable as kept ones (they tell you what doesn't work)

## How the AI Decides What to Try

The agent follows a rough strategy:

1. **Start simple**: Establish a baseline with the existing code
2. **Try different model types**: RandomForest, GradientBoosting, ExtraTrees, neural nets
3. **Tune hyperparameters**: Number of trees, depth, learning rate, regularization
4. **Try structural changes**: Feature selection, sample weighting, ensembles
5. **Learn from failures**: If deeper trees overfit, try shallower; if ensembles hurt, single models are better
6. **Diminishing returns**: As gains get smaller, try more radical ideas

The agent also considers the **simplicity criterion**: a tiny improvement from ugly complexity isn't worth it. Removing code and getting the same result is a win.

## Setting Up Your Own Autoresearch Project

To adapt this system to a different problem:

### 1. Define your metric

You need ONE number that the agent optimizes. Examples:
- S&P 500 forecasting: `combined_score` (directional accuracy - penalty for % error)
- Language model training: `val_bpb` (validation bits per byte, lower is better)
- Image classifier: test accuracy
- Recommendation system: NDCG@10

The metric must be:
- **Computable automatically** (no human judgment needed)
- **Reproducible** (same code → same score, or close to it)
- **Meaningful** (higher/lower actually means better)

### 2. Write your `prepare.py`

This handles everything fixed:
- Data loading and preprocessing
- Train/test split (test set must never be seen during training)
- The evaluation function
- Any constants

Make this file read-only for the agent.

### 3. Write your `train.py`

This is the starting point the agent will iterate on:
- A simple baseline model
- Clear structure the agent can understand and modify
- Prints the metric in a parseable format at the end

### 4. Write your `program.md`

Tell the agent:
- What file to modify
- What metric to optimize (and direction: higher or lower)
- How to run the code
- How to log results
- The keep/revert decision rule
- To never stop

### 5. Install dependencies and test

```bash
uv sync
uv run prepare.py   # one-time data setup
uv run train.py     # verify baseline works
```

### 6. Start the agent

```
"Read program.md and let's kick off a new experiment!"
```

Then walk away. Come back later to check `results.tsv`.

## Tips and Lessons Learned

From running 15 experiments on S&P 500 forecasting:

1. **Simple models often win**: RandomForest beat the neural network by a wide margin on this dataset (2182 training days is too few for deep learning).

2. **Small changes compound**: The best result (0.5472) came from three incremental improvements: RF → sample weighting → log2 features. No single change was dramatic.

3. **Most experiments fail**: Only 3 out of 15 experiments improved the score. This is normal and expected. The value is in trying many things quickly.

4. **Overfitting is the main enemy**: Deeper trees, ensembles, and neural nets all performed worse — likely because they memorized noise in the training data rather than learning real patterns.

5. **The agent should be autonomous**: The `NEVER STOP` instruction is important. If the agent pauses to ask "should I continue?", you lose the overnight/unattended benefit.

6. **Log everything**: Even failed experiments are valuable data. They tell the agent (and you) what doesn't work.

7. **The human's job is program.md**: Your leverage as a human is in crafting better instructions, not in manually tuning hyperparameters. Iterate on the research protocol, not the code.

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                        YOUR MACHINE                          │
│                                                              │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────────┐  │
│  │ program.md  │────>│  Claude Code  │────>│  train.py    │  │
│  │ (rules)     │     │  (AI agent)   │<────│  (modified)  │  │
│  └─────────────┘     │              │     └──────────────┘  │
│        ^              │  reads rules │            │          │
│        │              │  edits code  │            v          │
│     HUMAN             │  runs exps   │     ┌──────────────┐  │
│     edits             │  keeps/reverts│     │ uv run       │  │
│                       └──────────────┘     │ train.py     │  │
│                              │              │ > run.log    │  │
│                              v              └──────────────┘  │
│                       ┌──────────────┐            │          │
│                       │ results.tsv  │            v          │
│                       │ (all exps)   │     ┌──────────────┐  │
│                       └──────────────┘     │ prepare.py   │  │
│                              │              │ (read-only)  │  │
│                              v              │ data + eval  │  │
│                       ┌──────────────┐     └──────────────┘  │
│                       │ git branch   │                       │
│                       │ (winners     │                       │
│                       │  only)       │                       │
│                       └──────────────┘                       │
└──────────────────────────────────────────────────────────────┘
```

## Cloud vs Local

Two separate things are running:

| Component | Where | What it does |
|-----------|-------|-------------|
| Claude Code (AI reasoning) | Cloud (Anthropic API) | Reads program.md, decides experiments, edits code, interprets results |
| Training script | Local (your machine) | Runs the actual model training and evaluation |

The AI reasoning happens in the cloud via API calls. The computation (model training, data processing) happens locally on your machine. You need both — the AI brain to decide what to try, and the local compute to actually run it.

## FAQ

**Q: Does this actually work for stock prediction?**
A: The system works — it reliably finds improvements. Whether 55.8% directional accuracy is useful for trading is a separate question. Markets are extremely noisy, and past performance doesn't guarantee future results. This is a research/learning tool, not financial advice.

**Q: How many experiments can it run overnight?**
A: Depends on how long each experiment takes. Our S&P 500 experiments take ~30 seconds each, so you could run hundreds overnight. The original GPT training takes ~5 minutes per experiment, giving ~100 overnight.

**Q: Can I use a local AI model instead of Claude Code?**
A: In principle, yes — any coding agent that can read files, edit code, and run shell commands could follow program.md. But Claude Code via cloud API is the easiest path and what the system was designed for.

**Q: What if the agent gets stuck?**
A: The program.md instructs it to never stop. If it runs out of ideas, it should try more radical changes, re-read the code for new angles, or combine previous near-misses. You can also update program.md with new directions while it's running.

**Q: Can I run multiple agents in parallel?**
A: Yes — on separate branches (e.g., `sp500-research/mar22-agent1`, `sp500-research/mar22-agent2`). Each agent works independently, and you merge the best results later.

---

## Appendix: Annotated Reference Files

Below are the actual files from the S&P 500 project, annotated with comments explaining **why** each section exists and **how to adapt it** for your own project.

---

### File 1: `sp500_program.md` — The Research Protocol

This is the file YOU write. It's the instructions the AI agent follows. Every section serves a specific purpose.

```markdown
# S&P 500 7-Day Forecast — Autonomous Research Program
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# SECTION: Title
# Give your project a clear name so the agent knows what it's working on.

This is an experiment to autonomously improve an S&P 500 prediction algorithm.
# Brief one-liner describing the goal. Keep it simple.

## Setup
# ^^^^^^
# SECTION: Setup Checklist
# PURPOSE: Tell the agent what to do BEFORE experiments start.
# WHY: Without this, the agent might skip steps or start experimenting
#      on the wrong branch, corrupting your main codebase.

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `sp500-mar22`).
   The branch `sp500-research/<tag>` must not already exist.
   # WHY: Tags prevent branch name collisions across sessions.

2. **Create the branch**: `git checkout -b sp500-research/<tag>` from current master.
   # WHY: All experiments happen on a branch, never on master.
   #       This lets you revert freely without risk.

3. **Read the in-scope files**:
   - `sp500_prepare.py` — data fetching, feature engineering, evaluation. Do not modify.
   - `sp500_train.py` — the file you modify. Models, hyperparameters, feature selection.
   # WHY: The agent needs to understand the codebase before making changes.
   #       Listing files explicitly prevents it from wandering into unrelated code.

4. **Verify data exists**: Run `uv run sp500_prepare.py` to ensure data is cached.
   # WHY: First experiment shouldn't fail because data wasn't downloaded.

5. **Initialize results.tsv**: Create `sp500_results.tsv` with just the header row.
   # WHY: The agent needs the file to exist before appending to it.

6. **Confirm and go**.
   # WHY: Gives the human a chance to review before the loop starts.


## What the model predicts
# ^^^^^^^^^^^^^^^^^^^^^^^^^
# SECTION: Problem Definition
# PURPOSE: Tell the agent exactly what the model outputs.
# WHY: Without this, the agent might change what the model predicts
#      (e.g., predict weekly returns instead of daily direction).

For each of the next 7 days from a given "day 0":
- **Direction**: will the close be higher or lower than the previous day? (up/down)
- **% change from day 0**: cumulative percentage change from day 0's close


## Experimentation
# ^^^^^^^^^^^^^^^^
# SECTION: Rules of Engagement
# PURPOSE: Define what the agent CAN and CANNOT do.
# WHY: This is the most important section. Without clear boundaries,
#      the agent might modify the evaluation (cheating), install
#      random packages, or change the data pipeline.

Each experiment runs `uv run sp500_train.py`. It fetches data, trains models,
evaluates on the held-out test set (last 6 months), and prints metrics.

**What you CAN do:**
- Modify `sp500_train.py` — this is the only file you edit. Everything is fair game:
  - Model type (gradient boosting, random forest, neural net, ensemble, etc.)
  - Hyperparameters (learning rate, depth, estimators, etc.)
  - Feature selection or engineering (using features from sp500_prepare.py)
  - Training strategy (cross-validation, sample weighting, etc.)
  - Ensemble methods (stacking, blending, voting, etc.)
  - Any creative approach using the available packages (scikit-learn, torch, numpy, pandas)
# TIP: Be specific about what packages are available. The agent can only use
#      what's installed. Listing them prevents failed "pip install" attempts.

**What you CANNOT do:**
- Modify `sp500_prepare.py`. It is read-only.
- Install new packages.
- Modify the evaluation function. `evaluate_forecast` in sp500_prepare.py is ground truth.
- Look at test data during training (no data leakage).
# WHY: Each "CANNOT" rule prevents a specific failure mode:
#   - Modifying prepare.py = could cheat on evaluation
#   - Installing packages = could break the environment
#   - Data leakage = inflated scores that don't generalize

**The goal: maximize combined_score.** This is primarily directional accuracy
minus a small penalty for % prediction error. Higher is better.
Random baseline is ~0.50.
# CRITICAL: State the metric name, direction (higher/lower), and baseline.
#           The agent uses this exact text to know what to optimize.

**Simplicity criterion**: All else being equal, simpler is better.
A tiny improvement from ugly complexity isn't worth it.
A simplification that maintains performance is a win.
# WHY: Without this, the agent will keep adding complexity forever.
#       This gives it permission to delete code that isn't helping.


## Output format
# ^^^^^^^^^^^^^^
# SECTION: How to Parse Results
# PURPOSE: Tell the agent exactly what the output looks like.
# WHY: The agent needs to grep for specific lines to read scores.
#      If the format isn't documented, it won't know what to look for.

The script prints a summary:
---
combined_score:         0.523456
avg_direction_accuracy: 0.534567
avg_pct_mae:            1.1234
---

Extract the key metric:
  grep "^combined_score:" run.log
# TIP: Give the exact grep command. The agent will copy-paste this.


## Logging results
# ^^^^^^^^^^^^^^^^
# SECTION: Experiment Log Format
# PURPOSE: Define the TSV format for tracking all experiments.
# WHY: Without a consistent format, the log becomes unreadable.
#      Tab-separated prevents issues with commas in descriptions.

Log experiments to `sp500_results.tsv` (tab-separated):

  commit  combined_score  direction_accuracy  status  description

1. git commit hash (short, 7 chars)
2. combined_score (e.g. 0.523456) — use 0.000000 for crashes
3. avg_direction_accuracy (e.g. 0.534567) — use 0.000000 for crashes
4. status: `keep`, `discard`, or `crash`
5. short description of what this experiment tried


## The experiment loop
# ^^^^^^^^^^^^^^^^^^^^
# SECTION: The Core Loop
# PURPOSE: Step-by-step instructions for each experiment cycle.
# WHY: This is the "main function" of the agent's behavior.
#      Every step must be explicit — the agent follows these literally.

LOOP FOREVER:

1. Look at git state and current results
2. Modify `sp500_train.py` with an experimental idea
3. git commit
4. Run: `uv run sp500_train.py > run.log 2>&1`
   # NOTE: "> run.log 2>&1" redirects ALL output to a file.
   #        Without this, output floods the agent's context window.
5. Read results: `grep "^combined_score:\|^avg_direction_accuracy:" run.log`
6. If grep is empty, it crashed. Run `tail -n 50 run.log` to debug.
7. Record in sp500_results.tsv (do not commit this file)
   # WHY: results.tsv tracks ALL experiments including failures.
   #       Committing it would create merge conflicts on revert.
8. If combined_score improved: keep the commit (advance the branch)
9. If combined_score is equal or worse: `git reset --hard` to previous commit


**Ideas to try** (in rough priority order):
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# SECTION: Research Directions
# PURPOSE: Seed the agent with ideas so it doesn't start from zero.
# TIP: Order these from most promising to most speculative.
#      The agent will generally try them in this order.

- Different model types: RandomForest, XGBoost-style, neural nets (torch)
- Feature selection: drop noisy features, add interaction features
- Ensemble: train multiple model types and combine predictions
- Sample weighting: weight recent data more heavily
- Cross-validation: use time-series CV for better hyperparameter tuning
- Different targets: predict log returns instead of raw %
- Market regime detection: cluster historical periods, adapt strategy per regime
- Momentum/mean-reversion signals: different features for different horizons
- Calendar effects: earnings season, FOMC meetings, options expiry


**NEVER STOP**: Once the loop begins, do NOT pause to ask the human.
Run indefinitely until manually stopped.
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# SECTION: Autonomy Directive
# PURPOSE: Prevent the agent from stopping to ask "should I continue?"
# WHY: If you're sleeping, you want 100 experiments by morning,
#      not 3 experiments and a "should I keep going?" message.
```

### How to Write Your Own `program.md`

Use this template and fill in the blanks:

```markdown
# [PROJECT NAME] — Autonomous Research Program

[One-line description of what you're optimizing]

## Setup
1. Agree on a run tag (e.g. `[project]-[date]`)
2. Create branch: `git checkout -b [project]-research/<tag>`
3. Read: `[prepare_file]` (read-only), `[train_file]` (you modify)
4. Verify data: `uv run [prepare_file]`
5. Initialize `results.tsv`
6. Confirm and go

## What the model does
[Describe inputs, outputs, and the prediction task]

## Experimentation
**CAN do:** Modify `[train_file]` — [list what's fair game]
**CANNOT do:** Modify `[prepare_file]`, install packages, change evaluation
**Goal: [maximize/minimize] [metric_name].** [Direction]. Baseline is ~[value].
**Simplicity criterion**: simpler is better, all else equal.

## Output format
The script prints: [exact format]
Extract metric: `grep "^[metric_name]:" run.log`

## Logging
[TSV format with columns]

## The experiment loop
LOOP FOREVER:
1. Check state
2. Modify [train_file]
3. Commit
4. Run: `uv run [train_file] > run.log 2>&1`
5. Read: `grep "^[metric]:" run.log`
6. If crash: debug with `tail -n 50 run.log`
7. Log to results.tsv
8. If improved: keep
9. If not: `git reset --hard`

**Ideas to try:**
- [Idea 1]
- [Idea 2]
- ...

**NEVER STOP.**
```

---

### File 2: `sp500_prepare.py` — The Fixed Infrastructure

This is the file NOBODY edits during experiments. You write it once during setup. Annotated version:

```python
"""
S&P 500 7-Day Forecast — Data Preparation & Evaluation
Do not modify this file. The agent only modifies sp500_train.py.
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# This warning at the top reminds the agent not to touch this file.

Usage: uv run sp500_prepare.py
"""

# =====================================================================
# SECTION 1: CONSTANTS
# PURPOSE: Fixed values that define the problem. The agent cannot change these.
# =====================================================================

CACHE_DIR = Path.home() / ".cache" / "sp500_forecast"
FORECAST_HORIZON = 7          # predict 7 days ahead
TEST_MONTHS = 6               # last 6 months held out for testing
LOOKBACK_YEARS = 10           # how far back to fetch history
# TIP: Export constants that train.py needs (like FORECAST_HORIZON).
#      This ensures the agent uses the same values.

# =====================================================================
# SECTION 2: DATA FETCHING
# PURPOSE: Download data from free sources, cache it locally.
# WHY CACHED: So experiments don't re-download data every run (~30s saved).
# =====================================================================

def fetch_sp500() -> pd.DataFrame:
    """Fetch S&P 500 daily OHLCV data."""
    # Check cache first (expires after 12 hours)
    cached = _load_cache("sp500")
    if cached is not None:
        return cached
    # Download from Yahoo Finance (free, no API key needed)
    df = yf.download("^GSPC", ...)
    _save_cache("sp500", df)
    return df

# Same pattern for VIX, Treasury yields, Dollar index, Gold, Oil
# TIP: Each data source gets its own function + cache.
#      Add more sources by copying this pattern.

# =====================================================================
# SECTION 3: FEATURE ENGINEERING
# PURPOSE: Convert raw data into model-ready features.
# WHY HERE: Features are fixed across experiments. The agent experiments
#           with WHICH features to use, not HOW they're computed.
# =====================================================================

def build_features(...) -> pd.DataFrame:
    # Price returns at different lookback periods
    for lag in [1, 2, 3, 5, 10, 21]:
        df[f"return_{lag}d"] = close.pct_change(lag)

    # Technical indicators (RSI, MACD, Bollinger Bands, ATR)
    # Moving average ratios
    # Volume features
    # External indicators (VIX, Treasury, Dollar, Gold, Oil)
    # Calendar features (day of week, month)
    return df  # 35 features total

# =====================================================================
# SECTION 4: TARGET CONSTRUCTION
# PURPOSE: Define what we're predicting.
# =====================================================================

def build_targets(sp500: pd.DataFrame) -> pd.DataFrame:
    # For each day (1-7):
    #   direction_dayN: 1 if up, 0 if down (from previous day)
    #   pct_dayN: cumulative % change from day 0
    # TIP: Targets must be computable from historical data.
    #       No future data leakage allowed.

# =====================================================================
# SECTION 5: TRAIN/TEST SPLIT
# PURPOSE: Separate data the agent can train on from data used to evaluate.
# CRITICAL: Test data must NEVER be seen during training.
# =====================================================================

def train_test_split(features, targets):
    cutoff = features.index.max() - pd.DateOffset(months=TEST_MONTHS)
    # Everything before cutoff = training
    # Everything after cutoff = testing (last 6 months)
    # WHY time-based split: Financial data is sequential.
    #     Random splits would leak future information into training.

# =====================================================================
# SECTION 6: EVALUATION FUNCTION
# PURPOSE: The single source of truth for measuring model quality.
# THIS IS THE MOST IMPORTANT FUNCTION. The agent optimizes against this.
# =====================================================================

def evaluate_forecast(y_true_dir, y_pred_dir, y_true_pct, y_pred_pct) -> dict:
    # Directional accuracy: what % of up/down calls were correct?
    avg_dir_accuracy = ...  # primary metric

    # % prediction error: how far off were the % change predictions?
    avg_mae = ...  # secondary metric

    # Combined score: one number the agent optimizes
    combined_score = avg_dir_accuracy - 0.01 * avg_mae
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # WHY combined: Direction accuracy alone ignores magnitude.
    # The 0.01 weight means direction matters 100x more than MAE.
    # TIP: Tune this weight to balance what you care about.

# =====================================================================
# SECTION 7: PRINT RESULTS
# PURPOSE: Output metrics in a format the agent can grep.
# =====================================================================

def print_results(metrics):
    print("---")
    print(f"combined_score:         {metrics['combined_score']:.6f}")
    print(f"avg_direction_accuracy: {metrics['avg_direction_accuracy']:.6f}")
    print("---")
    # CRITICAL: The format here must match what program.md tells
    #           the agent to grep for. "combined_score:" at start of line.

# =====================================================================
# SECTION 8: CONVENIENCE LOADER
# PURPOSE: One function that does everything — called by train.py.
# =====================================================================

def load_all_data():
    """Fetch all data, build features/targets, split."""
    sp500 = fetch_sp500()
    vix = fetch_vix()
    # ... fetch all sources ...
    features = build_features(sp500, vix, ...)
    targets = build_targets(sp500)
    X_train, y_train, X_test, y_test = train_test_split(features, targets)
    return X_train, y_train, X_test, y_test, sp500
    # WHY return sp500: train.py needs it for the sample forecast display.
```

### How to Write Your Own `prepare.py`

Your prepare.py needs these sections (adapt to your problem):

1. **Constants** — fixed values exported to train.py
2. **Data loading** — fetch/read your dataset, with caching
3. **Feature engineering** — convert raw data to model inputs
4. **Target construction** — define what you're predicting
5. **Train/test split** — separate training from evaluation data
6. **Evaluation function** — compute ONE metric from predictions
7. **Print results** — output in grep-friendly format
8. **Convenience loader** — one function train.py calls to get everything

---

### File 3: `sp500_train.py` — The Experiment File

This is the file the AI AGENT edits. You write the initial version, then the agent takes over. Annotated:

```python
"""
S&P 500 7-Day Forecast — Training Script
This is the file the agent modifies to improve predictions.
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Remind the agent: this is YOUR file to experiment with.

Usage: uv run sp500_train.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# Import from prepare.py — the fixed infrastructure
from sp500_prepare import (
    FORECAST_HORIZON, load_all_data, evaluate_forecast, print_results
)
# TIP: Only import what you need from prepare.py.
#      The agent will swap model imports but keep these.

# =====================================================================
# SECTION 1: MODEL CONFIGURATION
# PURPOSE: Hyperparameters the agent experiments with.
# TIP: Put these at the top as named constants so they're easy to find.
# =====================================================================

DIRECTION_PARAMS = dict(
    n_estimators=800,     # number of trees
    max_depth=6,          # tree depth (controls complexity)
    min_samples_leaf=20,  # regularization
    max_features="log2",  # features per split
    n_jobs=-1,            # use all CPU cores
)

PCT_PARAMS = dict(
    n_estimators=800,
    max_depth=6,
    min_samples_leaf=20,
    max_features="log2",
    n_jobs=-1,
)
# WHY separate params: Direction (classification) and % change (regression)
# might benefit from different settings. The agent can tune them independently.

# =====================================================================
# SECTION 2: TRAINING FUNCTION
# PURPOSE: The main logic the agent modifies.
# =====================================================================

def train_and_evaluate():
    # --- Step 1: Load data (from prepare.py, never modified) ---
    X_train, y_train, X_test, y_test, sp500 = load_all_data()

    # --- Step 2: Separate targets ---
    dir_cols = [f"direction_day{d}" for d in range(1, FORECAST_HORIZON + 1)]
    pct_cols = [f"pct_day{d}" for d in range(1, FORECAST_HORIZON + 1)]
    y_train_dir = y_train[dir_cols].values  # shape: (n_train, 7)
    y_train_pct = y_train[pct_cols].values  # shape: (n_train, 7)
    y_test_dir = y_test[dir_cols].values
    y_test_pct = y_test[pct_cols].values

    # --- Step 3: Clean data ---
    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)
    # WHY: Some features (like RSI division) can produce inf values.
    #      Models crash on inf. Replace with 0 as a safe default.

    # --- Step 4: Sample weighting (agent-added improvement) ---
    n_train = len(X_train)
    decay = 0.999  # recent data weighted more
    sample_weights = np.array([decay ** (n_train - 1 - i) for i in range(n_train)])
    sample_weights /= sample_weights.sum() / n_train
    # WHY: Financial markets change over time (regime shifts).
    #      Weighting recent data more helps the model adapt.

    # --- Step 5: Scale features ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    # CRITICAL: fit on train, transform both. Never fit on test.

    # --- Step 6: Train models (one per forecast day) ---
    pred_dir = np.zeros_like(y_test_dir)
    for d in range(FORECAST_HORIZON):
        model = RandomForestClassifier(**DIRECTION_PARAMS, random_state=42)
        model.fit(X_train_scaled, y_train_dir[:, d], sample_weight=sample_weights)
        pred_dir[:, d] = model.predict(X_test_scaled)
    # WHY one model per day: Day 1 and Day 7 have different patterns.
    #     A single multi-output model might compromise on both.

    pred_pct = np.zeros_like(y_test_pct)
    for d in range(FORECAST_HORIZON):
        model = RandomForestRegressor(**PCT_PARAMS, random_state=42)
        model.fit(X_train_scaled, y_train_pct[:, d], sample_weight=sample_weights)
        pred_pct[:, d] = model.predict(X_test_scaled)

    # --- Step 7: Evaluate (using the fixed function from prepare.py) ---
    metrics = evaluate_forecast(y_test_dir, pred_dir, y_test_pct, pred_pct)
    print_results(metrics)
    # CRITICAL: Always call these exact functions. The agent reads the output
    #           to decide keep/discard. If the format changes, the loop breaks.

    # --- Step 8: Show a human-readable sample forecast ---
    last_idx = X_test.index[-1]
    last_close = sp500.loc[last_idx, "Close"]
    for d in range(FORECAST_HORIZON):
        direction = "UP" if pred_dir[-1, d] == 1 else "DOWN"
        pct = pred_pct[-1, d]
        price = last_close * (1 + pct / 100)
        print(f"  Day {d+1}: {direction}  {pct:+.2f}%  (${price:,.2f})")
    # WHY: This isn't used by the evaluation, but it makes results
    #      interpretable when you review the log.

if __name__ == "__main__":
    train_and_evaluate()
```

### How to Write Your Own `train.py`

Your initial train.py should:

1. **Import from prepare.py** — load data, evaluation function, constants
2. **Define configuration at the top** — easy for the agent to find and change
3. **Start with the simplest reasonable model** — don't over-engineer the baseline
4. **Call the evaluation function** — exact same one from prepare.py
5. **Print results in the expected format** — so the agent can grep them
6. **Optionally show human-readable output** — for your review

The agent will then rewrite this file hundreds of times, trying different approaches. Your job is just to give it a clean starting point.

---

### File 4: `results.tsv` — The Experiment Log

Created by the agent during setup. Here's what ours looked like after 15 experiments:

```
commit	combined_score	direction_accuracy	status	description
10af452	0.536543	0.547235	keep	baseline: gradient boosting, 35 features
5928dbc	0.545124	0.555300	keep	RandomForest 500 trees depth 6
cbf1251	0.546062	0.556452	keep	exponential sample weighting decay=0.999
70ca95c	0.538863	0.549539	discard	ensemble RF+GB probability averaging
67c9b38	0.537757	0.548387	discard	stronger decay 0.997 + depth 8 min_leaf 15
c293dd0	0.543392	0.554147	discard	feature selection top 20 by RF importance
5807174	0.542633	0.552995	discard	1000 trees depth 4 min_leaf 30
4018563	0.542819	0.552995	discard	ExtraTrees 500 depth 6
71cfae4	0.528983	0.539171	discard	PyTorch MLP 128h x 3 layers dropout 0.3
92c1725	0.546062	0.556452	discard	calibrated threshold per day (no improvement)
211dcb9	0.547229	0.557604	keep	800 trees max_features=log2
7716b62	0.542538	0.552995	discard	per-day hyperparams near/far
f3359c8	0.546867	0.557604	discard	train on last 3 years only
2f83bfd	0.546054	0.556452	discard	1200 trees
d903f32	0.546805	0.557604	discard	RF direction + GB pct regression
6ff902d	0.543771	0.554147	discard	multi-seed ensemble 3 seeds avg probs
```

Reading this log, you can see:
- **3 keeps, 12 discards** — most experiments fail, and that's fine
- **Score went from 0.5365 to 0.5472** — small but real improvement
- **What didn't work**: ensembles, neural nets, deeper trees, feature selection
- **What did work**: RandomForest, sample weighting, log2 feature sampling
