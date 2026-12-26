# Results

Summary figures only. Log loss scores the probabilities themselves, and lower is better. Brackets are 95% intervals from resampling matches.

| Period | Dates | Use |
|---|---|---|
| Training | to June 2024 | Fitting and every choice of settings |
| Test | July 2024 to February 2026 | Comparing models |
| Held back | from March 2026 | Scored once, after the model was frozen |

The nine leagues are England, Spain, Italy, Germany, France, the Netherlands, Portugal, Belgium and Turkey (top divisions).

## Against simpler models

Test period, 5,085 matches. The full model beats the combined ratings by 0.0124 log loss (0.0087 to 0.0162). Most of that comes from adding xG. Form, style, rest and players add about 0.002 more between them.

**On held-back matches the gain is smaller and not statistically clear.**

| Held-back matches | Number | Full model | Combined ratings | Difference |
|---|---|---|---|---|
| March to June 2026 | 910 | 1.0032 | 1.0108 | -0.0077 (-0.0158 to +0.0013) |
| 2026-27, to 8 November | 904 | 0.9546 | 0.9546 | 0.0000 (-0.0106 to +0.0101) |

## Against the bookmakers

The model trails every bookmaker price tested. Test period, bookmaker margin removed:

| Price | Matches | Model trails by |
|---|---|---|
| Bet365, before closing | 5,079 | 0.0036 (0.0002 to 0.0075) |
| Pinnacle, before closing | 4,428 | 0.0054 (0.0018 to 0.0096) |
| Bet365 closing | 5,081 | 0.0061 (0.0026 to 0.0102) |
| Pinnacle closing | 4,430 | 0.0088 (0.0047 to 0.0129) |

- **Another figure you may see:** an earlier comparison put the gap at 0.0041 (0.9651 against 0.9610) over 5,053 matches. Its odds were labelled Bet365 but were the market average for 2024-25 and Bet365 only from 2025-26. The model is the same. The Bet365 rows above replace it.
- **Held-back matches:** the gaps were wider and less certain. It trailed Bet365 by 0.0082 (-0.0037 to +0.0208) before closing, over 902 matches, and by 0.0107 (-0.0020 to +0.0229) at closing, over 905.
- **Combining the two:** given Pinnacle's closing price, the best weight for the model was 0.00 (-0.13 to 0.12). It adds nothing measurable to that price.
- **Betting backtest:** equal stakes whenever the model saw an edge above 5% would have returned -10.1% (-15.7% to -4.2%) at Bet365's closing prices, and -4.4% (-10.2% to +1.4%) at Pinnacle's.

## Simulator

Five biggest leagues, test period. For the match result, the version with team style scored 0.9732 log loss, against 0.9764 for a plain goals model on the same ratings.

| | Real | Simulated |
|---|---|---|
| Goals per match | 2.80 | 2.80 |
| Corners per match | 9.59 | 9.69 |
| Draws | 25.1% | 24.5% |
| 0-0 | 6.1% | 6.9% |

It is slightly worse than the plain goals model at total goals (0.6039 against 0.6019). It also produces too few comebacks: home teams behind at half-time avoided defeat 32.0% of the time in reality and 28.2% in simulation. The table and the comeback figures are for the version without team style.

## What didn't work

- Recent results added nothing once the ratings were in.
- Playing style, managers and player types added nothing measurable on top of xG.
- Gradient boosting and a small neural network did worse than plain logistic regression.
- Knowing the official line-up, rather than the expected one, made no measurable difference.
- A more detailed player rating did not improve the model.
