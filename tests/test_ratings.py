"""The ratings must never see the future. Synthetic matches only."""
import numpy as np, pandas as pd, pytest
from soccer_model.ratings import elo, goals, xg


@pytest.fixture(scope="module")
def league():
    rng = np.random.default_rng(0); n = 12; att = rng.normal(0, .35, n); dfn = rng.normal(0, .35, n); rows = []
    day = pd.Timestamp("2020-01-04")
    for _ in range(80):
        t = rng.permutation(n)
        for h, a in zip(t[:6], t[6:]):
            lh, la = np.exp(.3 + .25 + att[h] - dfn[a]), np.exp(.3 + att[a] - dfn[h])
            rows.append((day, f"t{h}", f"t{a}", rng.poisson(lh), rng.poisson(la), lh, la))
        day += pd.Timedelta(days=7)
    p = pd.DataFrame(rows, columns="date home_team_id away_team_id hg ag lh la".split())
    p["competition"] = p["home_league"] = p["away_league"] = "L1"
    p.attrs["net"] = {f"t{i}": att[i] + dfn[i] for i in range(n)}
    return p


CUT = pd.Timestamp("2021-01-01")

def scramble_future(p, cols):
    q = p.copy(); i = np.flatnonzero(p.date >= CUT); q.loc[i, cols] = p.loc[np.random.default_rng(1).permutation(i), cols].values
    return q

def run_elo(p):
    o = elo.run_elo(elo.prep_arrays(p), **elo.TUNED); return np.c_[o["pre_h"], o["pre_a"]]

def run_goals(p): return goals.run(p, start="2020-06-01")

def run_xg(p):
    h = p.rename(columns=dict(date="kickoff", home_team_id="team_id", away_team_id="opp_id", home_league="team_league", away_league="opp_league", hg="gf", ag="ga", lh="xg", la="xg_opp"))
    o = xg.run(xg.prep(h.assign(neutral_venue=False)), *xg.target(h, "blend", xg.W_GOALS), **xg.TUNED); return np.c_[o["mu_h"], o["mu_a"]]


@pytest.mark.parametrize("f", [run_elo, run_xg])
def test_scrambling_the_future_leaves_the_past_alone(league, f):
    a, b = f(league), f(scramble_future(league, ["hg", "ag", "lh", "la"])); past = (league.date <= CUT).values
    assert np.array_equal(a[past], b[past]) and not np.allclose(a[~past], b[~past])

def test_goals_model_does_not_see_the_future(league):
    a, b = run_goals(league), run_goals(scramble_future(league, ["hg", "ag"])); past = league.date.values[a[:, 0].astype(int)] <= np.datetime64(CUT)
    assert past.sum() > 100 and np.array_equal(a[past], b[past]) and not np.allclose(a[~past], b[~past])

def test_ratings_recover_true_strength(league):
    late = league.tail(60); true = late.home_team_id.map(league.attrs["net"]).values - late.away_team_id.map(league.attrs["net"]).values
    e = run_elo(league)[-60:]; g = run_goals(league)[-60:]; x = run_xg(league)[-60:]
    for est in (e[:, 0] - e[:, 1], np.log(g[:, 1] / g[:, 2]), np.log(x[:, 0] / x[:, 1])): assert np.corrcoef(est, true)[0, 1] > .8

def test_outcome_probabilities_sum_to_one():
    lh, la = np.array([1.6, .8]), np.array([1.1, 2.0]); H, D, A, _ = goals.probs(lh, la, -.04)
    assert np.allclose(H + D + A, 1) and H[0] > A[0] and H[1] < A[1] and np.allclose(xg.dc_probs(lh, la), np.c_[H, D, A])
