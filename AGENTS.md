# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Environment

This is a Python-based Bayesian election forecasting project with multiple environment setup options.

### Recommended Setup: Pixi (Modern, Fast)
```bash
# Install Pixi if not already installed
# macOS/Linux: curl -fsSL https://pixi.sh/install.sh | bash
# Or visit: https://pixi.sh/latest/

# Clone and enter project directory
cd models

# Activate Pixi environment (automatically installs dependencies)
pixi shell

# Run commands using pixi
pixi run test
pixi run train
pixi run viz
```

### Alternative: Conda (Traditional)
```bash
# Create and activate the conda environment
conda env create -f environment.yml
conda activate models

# Install additional development dependencies if needed
pip install -e .
```

## Development Workflow

### Branching Strategy

**ALWAYS create a feature branch before making changes:**

```bash
# Start any new work
git checkout main
git pull origin main
git checkout -b feature/descriptive-name

# Work on your changes
# ... make changes ...

# When ready to merge
git push origin feature/descriptive-name
# Create PR through GitHub
```

**Branch Naming Convention:**
- `feature/` - New features or enhancements
- `fix/` - Bug fixes  
- `refactor/` - Code refactoring without functionality changes
- `test/` - Adding or improving tests
- `docs/` - Documentation updates

**Critical Rule**: Never commit directly to `main`. Always use feature branches and pull requests.

## Common Commands

### With Pixi (Recommended)
```bash
# Testing
pixi run test              # Run all tests
pixi run test-cov          # Run tests with coverage
pixi run format            # Format code with black
pixi run lint              # Check code formatting
pixi run notebook          # Start Jupyter Lab

# Legislative model operations
pixi run train             # Train default model
pixi run viz               # Visualize latest model
pixi run diagnose          # Diagnose latest model
pixi run predict           # Generate predictions

# Presidential model operations
pixi run presidential-train           # Train presidential model
pixi run presidential-export          # Export dashboard JSON files
pixi run presidential-export-web      # Export AND copy to estimador-web
```

### With Conda/Python
```bash
# Testing
pytest                     # Run all tests
pytest --cov=src           # Run tests with coverage
pytest -m "not optional"   # Run only non-optional tests
pytest tests/test_dataset.py  # Run specific test file
```

### Next legislative election (nowcast)

2025-05-18 is the last historical election. The legislative model of record is the random walk
(`src/forecast_rw.py`, chosen by the November 2026 six-election backtest; `docs/bias_test_2026-11-24.md`
for the bias forms that were tested and not adopted). A party's leans add up to zero only over the firms
that ever asked about it, the owner's choice of 24 December 2026 (`docs/house_reference_2026-12-24.md`).
Each district carries part of what the European and presidential elections held since the last legislative
one showed of each party's map (`src/processing/in_between.py`, tested in `docs/DISTRICT_FACTOR_PROTOCOL.md`).
Read the "if the election were today" estimate with `pixi run nowcast`; once an election is called, `pixi run forecast <YYYY-MM-DD>`. Both use
4 x 2000+2000 draws (about 50 minutes on the Mac), write `outputs/WIP_legislative_..._rw_<date>`, and
check the gate on every value in `run.json`: rename the folder `ACCEPTED_` only when it passes. Set
`ESTIMADOR_WIKIPEDIA_POLLS` to the poll feed's CSV, and pass `--as-of` to freeze the input date.

The nowcast is live on estimador.pt (`/eleicoes/proximas-legislativas`). `scripts/nowcast_daily.sh`,
run hourly by launchd (`ops/launchd/pt.estimador.nowcast.plist`) from the dedicated checkout
`~/code/estimador-elections-live`, refits when the poll feed holds new polls, renames the run
`ACCEPTED_` only when the gate passes, exports it with `src/export_nowcast_web.py` and pushes the
data to estimador-web's main. The runbook is `docs/live_nowcast.md`.

**What the export writes beside the estimate**: how often each party wins its first, second... seat in each district
(`at_least` in `district_forecast.json`; the site draws from it which seats are safe or open, tested in
`docs/district_seats_2026-12-25.md`), the 308 municipalities (`src/election_night/municipality_files.py`,
`municipalities.json`), what stands behind it (`src/nowcast_context.py`, `context.json`: past misses, joint lists, what each
poll changed, JPP's seat in Madeira, governments at the same month) and every estimate published so far (`src/nowcast_history.py`, `history.json` and
`history.csv`; `--rebuild` makes them again from estimador-web's git log). A failure there prints a note and never holds the
estimate back. Two sentences the site writes by rule from these files (what moved in six months, how far a majority is) are
tried on past elections by `python -m src.evaluation.live_sentences RUN` (`docs/live_sentences_2026-12-25.md`).

**How governments, Presidents and leaders are rated** (`src/popularity.py`): one level a month since 2009 from
every firm's ratings in the released ERC set, each firm with a lean and a slope of its own (some pull every rating
towards the middle, so a plain average misleads). The election model does not read it. Its output is on the site since
the owner's yes of 24 December 2026 and is made again by hand after each new release of ratings (the module's docstring
has the command); the released ratings themselves stay in estimador-data's ignored `data/`.

**Vote transfers** (`src/vote_transfers/`, `docs/vote_transfers.md`): one table from every survey, the
official totals and a correction for switchers who forget, for "2025 to now", for past pairs, by município and on
election night. Every way of also reading the parishes' results for the national table was tried and lost to the polls
alone on Britain's real pairs of elections (25 December 2026): read that part of the document before trying another. Its
survey tables are unpublished ERC breakdowns: they stay in estimador-data's ignored `data/`, and the job writes the
page's file only when `TRANSFERS` is set.

The earlier GP model stays for comparison: `pixi run train` (placeholder date 2029-10-07, far
enough out to keep its 90-day campaign GP out of the fit), `pixi run predict` and `pixi run nowcast-gp`.

### Running the Election Model

All model commands should be run from the project root directory using the module syntax:

```bash
# Train a new model
python -m src.main --mode train --election-date 2029-10-07 --output-dir outputs --draws 1000 --tune 1000

# Generate visualizations from a saved model
python -m src.main --mode viz --load-dir outputs/latest

# Generate diagnostic plots
python -m src.main --mode diagnose --load-dir outputs/latest

# Generate election predictions
python -m src.main --mode predict --load-dir outputs/latest

# Visualize raw data
python -m src.main --mode visualize-data --election-date 2029-10-07 --output-dir outputs/data_viz

# Run cross-validation
python -m src.main --mode cross-validate --output-dir outputs/cv_results --draws 500 --tune 500
```

## Architecture Overview

### Core Components

1. **ElectionsFacade** (`src/models/elections_facade.py`): Main interface that simplifies interaction with the election model system. Provides methods for data loading, model training, inference, and visualization.

2. **Model Classes**:
   - `BaseElectionModel` (`src/models/base_model.py`): Abstract base class for all election models
   - `StaticBaselineElectionModel` (`src/models/static_baseline_election_model.py`): Model with static baseline support
   - `DynamicGPElectionModel` (`src/models/dynamic_gp_election_model.py`): Model with Gaussian Process dynamics

3. **ElectionDataset** (`src/data/dataset.py`): Manages loading and processing of polling data, election results, and economic indicators

4. **Data Processing**:
   - `src/data/loaders.py`: Functions for loading various data sources
   - `src/processing/`: Forecasting, seat prediction, and electoral system calculations

### Model Architecture

The system implements a Bayesian hierarchical model with:
- Baseline party support using long-term averages
- Time-varying components via Gaussian Process priors
- House effects for polling organization biases
- Election-specific dynamics

Key model parameters:
- `baseline_timescales`: GP timescales for baseline trends (default: [365] days)
- `election_timescales`: GP timescales for election-specific trends (default: [14, 60] days)

### Data Sources

The model integrates multiple data types:
- Poll data: marktest_polls.csv (the history; last collected 18 Sep 2025, needs a manual Marktest login) plus wikipedia_legislative_polls.csv (every poll since the 18 May 2025 election, parsed from a verbatim snapshot in `data/wikipedia/` by `python -m src.data.wikipedia_polls <snapshot> data/wikipedia_legislative_polls.csv`; set `ESTIMADOR_WIKIPEDIA_POLLS` to a fresher CSV with the same columns, such as the daily scrape's in estimador-data). `ElectionDataset._load_polls` adds the Wikipedia polls the Marktest list lacks (same pollster, fieldwork end within 3 days = same poll), drops polls dated on an election day (exit polls) and counts a rolling tracker release (Pitagórica's weekly n=804) only by its new interviews. polls_renascenca.tsv and popstar_sondagens_data.csv are not loaded.
- Election results: legislativas_*.parquet files
- Economic indicators: gdp.csv

### Model Modes

- `train`: Fit a new model and save results
- `viz`: Generate visualization plots from saved models
- `diagnose`: Generate MCMC diagnostic plots
- `predict`: Generate election outcome forecasts
- `visualize-data`: Plot raw input data
- `cross-validate`: Perform cross-validation on historical elections

### Key Parameters for Training

- `--draws`: Posterior samples per chain (default: 1000)
- `--tune`: Tuning/warmup steps (default: 1000)
- `--target-accept`: NUTS target acceptance rate (default: 0.95)
- `--cutoff-date`: Exclude data after this date for retrodictive testing
- `--notify`: Send completion notifications via ntfy.sh

## Output Structure

Models are saved to timestamped directories under `outputs/` with a symbolic link at `outputs/latest` pointing to the most recent run.

### Output Folder Naming Convention

To distinguish between intermediate/test runs and validated runs ready for production:

```
outputs/
├── ACCEPTED_presidential_2026_v1_zerosumnormal/    # ✓ Validated, ready for reporting
├── ACCEPTED_presidential_2026_v1_diagnostics/      # ✓ Associated diagnostics
├── presidential_reactive/                          # Intermediate test run
├── presidential_final/                             # Intermediate test run
├── presidential_20251208_143022/                   # Timestamped run
└── latest_presidential -> ACCEPTED_...             # Symlink to current best
```

**Prefix Convention:**

| Prefix | Meaning | Action |
|--------|---------|--------|
| `ACCEPTED_` | Validated run, ready for production/reporting | Keep, use for dashboards |
| `WIP_` | Work in progress, do not use for reporting | Keep temporarily |
| `TEST_` | Experimental run, may be deleted | Safe to delete |
| (none) | Intermediate run, subject to cleanup | Review before deleting |

**Version Format:**
```
ACCEPTED_{model}_{election}_{version}_{description}
         │        │          │         └── Key feature (zerosumnormal, gp, etc.)
         │        │          └── v1, v2, v3...
         │        └── Election year (2026)
         └── Model type (presidential, legislative)
```

**When to mark as ACCEPTED:**
- All MCMC diagnostics pass (rhat < 1.01, ESS > 400, no divergences)
- Results reviewed and validated against raw data
- House effects and trajectories are sensible
- Ready to be used for public reporting/dashboards

## Presidential Model & Website Deployment

### Presidential Model Configuration

**Default settings (as of Jan 2026):**
- `--innovation-sd 0.08`: Allows faster response to recent poll movements
- Uninformative house effect priors (no parliamentary data by default)

These defaults were chosen because a single pollster (Pitagórica) dominated January 2026 polling, making it impossible to distinguish pollster bias from genuine candidate movement. The uninformative priors let recent polls drive the forecast directly.

**Optional flags:**
- `--use-parliamentary-house-priors`: Use house effects estimated from parliamentary elections (use when multiple pollsters are active)
- `--innovation-sd 0.05`: More conservative, slower response to polls

### Complete Workflow: Train, Export, and Deploy

#### Step 1: Add New Polls (if any)

New polls are added to `data/presidenciais_polls_2026.parquet`. Ensure all polls are normalized to 100% (excluding undecided voters) for consistency.

#### Step 2: Train the Model

```bash
# Train with a descriptive output directory name
pixi run presidential-train --output-dir outputs/presidential_jan16_final
```

This will:
- Load all polls from the parquet file
- Train the Bayesian model (~20-30 seconds)
- Save trace, forecasts, and diagnostic plots
- Update the `latest_presidential` symlink

#### Step 3: Export and Copy to Website

```bash
# Export JSON files AND copy to estimador-web in one command
pixi run presidential-export-web --trace-path outputs/presidential_jan16_final/trace.zarr
```

This exports 12 JSON files and copies them to `../estimador-web/public/data/`.

#### Step 4: Push to Website

```bash
cd ../estimador-web
git add public/data/presidential_*.json
git commit -m "feat: update presidential forecast with latest polls"
git push
```

The website will automatically rebuild and deploy via Vercel/Netlify.

#### Quick Reference (All-in-One)

```bash
# Full workflow from models repo
pixi run presidential-train --output-dir outputs/presidential_jan16_final && \
pixi run presidential-export-web --trace-path outputs/presidential_jan16_final/trace.zarr && \
cd ../estimador-web && \
git add public/data/presidential_*.json && \
git commit -m "feat: update presidential forecast" && \
git push && \
cd ../models
```

**To use the old parliamentary house effect priors:**
```bash
pixi run presidential-train --use-parliamentary-house-priors --innovation-sd 0.05 --output-dir outputs/presidential_YYYYMMDD
```

### Generated Dashboard Files

The export script generates 12 JSON files for the web dashboard:

| File | Description |
|------|-------------|
| `presidential_forecast.json` | Election day forecast with credible intervals |
| `presidential_win_probabilities.json` | Win/leading probabilities per candidate |
| `presidential_trends.json` | Time series of support over campaign |
| `presidential_snapshot_probabilities.json` | "If elections were today" probabilities |
| `presidential_trajectories.json` | Spaghetti plot data (100 posterior samples) |
| `presidential_house_effects.json` | Pollster bias estimates |
| `presidential_polls.json` | Raw poll data for overlay |
| `presidential_runoff_pairs.json` | Second round matchup probabilities (election day) |
| `presidential_snapshot_runoff_pairs.json` | Second round matchups (as of last poll) |
| `presidential_runoff_changes.json` | Changes in runoff probabilities since previous poll |
| `presidential_head_to_head.json` | Top 2 candidate head-to-head over time |
| `presidential_changes.json` | Changes in win probabilities since previous poll |

See `docs/WEBSITE_DEPLOYMENT_LOG.md` for deployment history and current production version.