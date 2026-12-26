# Soccer match model

Forecasts for soccer matches: the chance of a home win, draw or away win, and a simulator that plays a match out in 5-minute blocks.

**The short version:** on the test matches the model clearly beats standard team ratings, though on later held-back matches the gain was smaller and not statistically clear. It does not beat the bookmakers: it trails Bet365 by 0.004 log loss on prices taken before closing and by 0.006 at closing, and it lost money in a betting backtest.

## Results

5,085 matches from nine European leagues, July 2024 to February 2026. Settings were chosen on earlier seasons only. Lower log loss is better.

| Forecast | Log loss | Correct result |
|---|---|---|
| Home advantage only | 1.0743 | 43.3% |
| Elo ratings | 0.9835 | 52.6% |
| Goals model (Dixon-Coles) | 0.9812 | 52.1% |
| Ratings combined | 0.9774 | 52.4% |
| Ratings + expected goals (xG) | 0.9673 | 53.4% |
| **Full model** | **0.9650** | **53.6%** |

On the same matches, the bookmakers do better:

| Bookmaker price | Matches | Model | Bookmaker | Model trails by (95% interval) |
|---|---|---|---|---|
| Bet365, before closing | 5,079 | 0.9649 | 0.9613 | 0.0036 (0.0002 to 0.0075) |
| Bet365 closing | 5,081 | 0.9651 | 0.9590 | 0.0061 (0.0026 to 0.0102) |
| Pinnacle closing | 4,430 | 0.9623 | 0.9534 | 0.0088 (0.0047 to 0.0129) |

The gap depends on when the price is taken. Closing prices are the last ones before kickoff, so they include late news and are harder to match. Earlier prices are the fairer comparison, because this version of the model doesn't know the official line-ups.

[RESULTS.md](RESULTS.md) has the held-back matches, the betting backtest, the simulator and what didn't work.

## How it works

1. **Team ratings.** Three separate ratings per team: Elo, a goals model that weights recent matches more, and a rating learned from goals and xG together. Each uses only matches played before the day it predicts.
2. **Match model.** The ratings go in with recent form, playing style, rest and travel, and player strength. Five model types are tuned season by season, then combined.
3. **Simulator.** A separate model for the five biggest leagues. It simulates shots, goals, corners, fouls and cards, and can start from a live score.

## How I tried to keep it honest

- **Three time periods.** Training ends in June 2024 and testing in February 2026. Later matches were held back and scored once, after the model was frozen.
- **No looking ahead.** Scrambling future results must leave every earlier rating unchanged. The tests in this repo check that.
- **A leak that was caught.** An early version used days until each team's next match. Late in a season that gives away who reached playoffs and finals, so it was removed and everything refitted before the held-back matches were scored.

## What's here

| Path | Contents |
|---|---|
| `soccer_model/ratings/` | Elo, goals model and xG ratings |
| `soccer_model/match/` | Model types, season-by-season tuning, scoring |
| `soccer_model/simulator/` | Ratings, fitting, calibration and simulation engine |
| `tests/` | Tests on made-up matches |

The match data comes from third parties and isn't mine to share, so it isn't included. Neither are the fitted models or the code that builds the form, style and player inputs. That means you can read the code and run the tests, but not reproduce the results from this repo alone.

## Run the tests

Needs Python 3.12.

```bash
pip install -r requirements.txt
python -m pytest
```
