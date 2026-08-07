# odds-calibration

Are bookmaker odds efficiently priced? I pull twenty years of
football closing lines, test how calibrated the market's implied probabilities
actually are, train models to compete with them, and simulate whether any
disagreement survives the bookmaker's margin under Kelly staking.

**Result on 7,600 Premier League matches (2005–2024):** the market's implied
probabilities are calibrated to within 0.55 percentage points on average. Neither
model beats them. The better model recovers 54% of the bookmaker's margin —
genuine predictive signal, and still a losing strategy. Full numbers below.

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

English Premier League, 2005–2024. **7,600 matches** with closing odds, mean
bookmaker margin **4.85%**. Models are evaluated walk-forward: trained on all
completed seasons, tested on the next, rolling forward.

| | Market | Elo-logistic | GBM |
|---|---|---|---|
| Brier score (walk-forward) | **0.5676** | 0.5792 | 0.6019 |
| Expected calibration error | **0.0055** | 0.0100 | 0.0394 |
| Strategy ROI/bet after margin | n/a | −2.15% | −3.82% |

Lower is better for both metrics. Three-way uniform guessing scores 0.6667.

### The market is very well calibrated

An ECE of 0.0055 means that across the whole sample, the market's stated
probability and the observed frequency differ by an average of **half a
percentage point**. Bin by bin:

| Predicted | Observed | n | Deviation |
|---|---|---|---|
| 0.068 | 0.072 | 1,274 | +0.004 |
| 0.153 | 0.154 | 3,540 | +0.001 |
| 0.259 | 0.261 | 8,635 | +0.002 |
| 0.347 | 0.332 | 2,915 | **−0.015** |
| 0.447 | 0.443 | 2,237 | −0.004 |
| 0.546 | 0.563 | 1,694 | **+0.017** |
| 0.647 | 0.654 | 1,206 | +0.007 |
| 0.748 | 0.738 | 835 | −0.010 |
| 0.838 | 0.834 | 440 | −0.004 |
| 0.917 | 0.917 | 24 | 0.000 |

The largest bin — 8,635 outcomes priced near 0.26, which is where draws cluster —
is calibrated to within 0.002. Longshots at 0.07 are calibrated to 0.004.

Two small pockets do show up, and they point the same direction: outcomes priced
around **0.35 are overpriced by 1.5 points**, while outcomes priced around
**0.55 are underpriced by 1.7 points**. That is a mild favourite-longshot bias
surviving in the middle of the distribution, not at the tails where it is usually
discussed. It is real but thin, and as the strategy results show, thinner than the
margin.

### Neither model beats the market

The Elo-logistic baseline closes **88%** of the market's improvement over uniform
guessing; the gradient booster manages only 65%. Adding features made things
*worse*, which is the expected outcome when the extra features carry noise rather
than signal and the model has enough capacity to fit it.

The calibration column shows why, and the chain is worth following:

| | ECE | Bets placed | ROI/bet |
|---|---|---|---|
| Market | 0.0055 | n/a | n/a |
| Elo-logistic | 0.0100 | 5,208 | −2.15% |
| GBM | 0.0394 | 6,791 | −3.82% |

The GBM is **7x less calibrated than the market and 4x less than the baseline**.
A miscalibrated model is an overconfident one, and overconfidence is expensive
here in a specific mechanical way: the strategy bets whenever the model's
probability exceeds the market's by 3 points, so an overconfident model
manufactures more disagreements. The GBM found 1,583 more "edges" than the
baseline and lost 78% more per bet on them.

Brier score alone would have told you the GBM was worse. ECE tells you *why* —
not that it ranked outcomes badly, but that it did not know how sure it was.

### Where the edge actually goes

This is the finding worth stating plainly. At a 4.85% margin, betting with **zero
skill** returns −4.63% per bet. The Elo-logistic strategy returned **−2.15%**, so
it recovered **54% of the bookmaker's margin**. The GBM recovered 17%.

So the model does contain real predictive information. It is simply not enough:
half a margin is still half a margin, and over 5,208 bets at quarter Kelly the
bankroll went to zero with a 100% drawdown.

That combination — genuine signal, insufficient signal — is the honest summary of
this market. A model good enough to halve the house edge is still a losing model.

### What this does not claim

- Bet365 closing lines only. Sharper books (Pinnacle) may price differently; the
  loader collects Pinnacle columns but this run does not compare them.
- One league, one era. Lower divisions and smaller markets are less efficiently
  priced and are the obvious place to look next.
- Closing odds, not opening odds. The closing line is the sharpest price a book
  ever shows, so this is the hardest possible benchmark.
- No live execution assumptions: no stake limits, no line movement, no account
  restrictions, all of which make real-world results worse rather than better.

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

## Data

Historical results and closing odds from [football-data.co.uk](https://www.football-data.co.uk/data.php)
(free, no key). Raw CSVs cache to `data/raw/`, which is gitignored.

