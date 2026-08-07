# odds-calibration

Are bookmaker odds efficiently priced? This repo measures it: pull twenty years of
football closing lines, test how calibrated the market's implied probabilities
actually are, train models to compete with them, and simulate whether any
disagreement survives the bookmaker's margin under Kelly staking.

The honest prior: closing lines at major books are among the sharpest public
probability forecasts anywhere, so the expected result is that edges mostly
evaporate after the margin. The interesting output isn't a profit curve — it's
*where* the market is and isn't calibrated (favourite-longshot bias being the
classic pocket), and how close a simple model can get to matching it.

## What's here

```
odds-calibration/
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/odds_calibration/
│   ├── __init__.py
│   ├── ingest.py         # football-data.co.uk downloader, schema normalisation
│   ├── calibration.py    # implied probs, Brier score, reliability tables, ECE
│   ├── features.py       # Elo, rolling form, rest days - no lookahead
│   ├── model.py          # Elo-logistic baseline vs gradient boosting
│   ├── backtest.py       # walk-forward by season, never random splits
│   └── strategy.py       # fractional Kelly with an edge threshold
├── scripts/
│   └── run_pipeline.py   # end-to-end run, prints the results table
├── tests/
│   ├── __init__.py
│   ├── synthetic.py      # fake league with KNOWN true probabilities
│   └── test_all.py       # 12 tests, incl. the no-lookahead tamper test
└── data/                 # gitignored; created on first download
```

`tests/synthetic.py` is a test fixture, not a script you run. It generates a fake
league where the true outcome probabilities are known exactly, which is the only
way to test that the calibration maths is right — on real data you never observe
the true probability, only the outcome.

## Run it

Step-by-step setup, including exactly which folders to create and which files
appear on their own, is in [SETUP.md](SETUP.md).

```bash
pip install -r requirements.txt
pytest                          # or: python tests/test_all.py

# full pipeline — downloads free CSVs from football-data.co.uk on first run
python scripts/run_pipeline.py --league E0 --from 2005 --to 2024
```

Leagues follow football-data.co.uk codes: `E0` Premier League, `D1` Bundesliga,
`SP1` La Liga, `I1` Serie A, `F1` Ligue 1.

## Results

Fill from a real run: `python scripts/run_pipeline.py --league E0 --from 2005 --to 2024`

| | Market | Elo-logistic | GBM |
|---|---|---|---|
| Brier score (walk-forward) | | | |
| Expected calibration error | | | |
| Strategy ROI/bet after margin | n/a | | |

Lower Brier is better; 3-way uniform guessing scores 0.6667. Lower ECE is better;
it is the average gap between predicted probability and observed frequency.

## Design decisions that matter

**No lookahead, enforced by test.** *Lookahead* (or lookahead bias) is when a
feature accidentally contains information that did not exist yet at prediction
time. A model that "knows" a team's end-of-season form when predicting their
September match will look brilliant in backtest and fail completely in
production, because in production the future has not happened yet.

It creeps in easily: computing a season average over the whole dataset, using a
final league table, or standardising features on statistics drawn from the full
sample. Here, every feature for match *i* is computed only from matches that
finished before *i*, and `build_features` walks the frame in date order,
recording features first and updating state only afterwards.

This is enforced rather than claimed. `test_no_lookahead_in_features` changes
the result of the *last* match in the dataset and asserts that no *earlier*
match's features move. If any did, information would be flowing backwards
through time.

**Walk-forward only.** Random splits leak future team strength into training
and flatter every model. Training expands season by season; each season is
predicted exactly once, out of sample.

**Overround removal is a modelling choice.** Proportional removal is the
textbook baseline; the power method pushes more margin onto longshots, which
matches observed bookmaker shading. Both implemented; the reliability tables
show the difference.

**Quarter Kelly, not full.** Full Kelly is optimal only under exactly correct
probabilities. Model probabilities are estimates, and overbetting a wrong edge
is ruinous, so the simulator defaults to 0.25 with a minimum-edge filter.

## Extension roadmap

- [ ] Dixon-Coles bivariate Poisson on goals (should beat Elo-logistic)
- [ ] Compare Bet365 vs Pinnacle lines — sharp vs soft book calibration
- [ ] Opening vs closing line movement as a feature
- [ ] Per-outcome calibration (is the draw systematically mispriced?)
- [ ] CLV tracking: grade the strategy on closing-line value, not just P&L

## Data

Historical results and closing odds from [football-data.co.uk](https://www.football-data.co.uk/data.php)
(free, no key). Raw CSVs cache to `data/raw/`, which is gitignored.

---

Built with AI-assisted development. Not betting advice; the whole point is that
the market is hard to beat.
