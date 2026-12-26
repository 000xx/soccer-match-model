"""Model classes and the walk-forward runner, on synthetic matches."""
import numpy as np, pandas as pd
from scipy.optimize import check_grad
from soccer_model.match import metrics, models, walk_forward


def table(n=2400, seed=0):
    rng = np.random.default_rng(seed); x = rng.normal(size=(n, 3))
    lh, la = np.exp(.35 + .4 * x[:, 0]), np.exp(.1 - .4 * x[:, 0]); hg, ag = rng.poisson(lh), rng.poisson(la)
    d = pd.Timestamp("2020-07-01") + pd.to_timedelta(np.sort(rng.integers(0, 1460, n)), unit="D")
    return pd.DataFrame(dict(match_id=np.arange(n), kickoff_date=d, competition=rng.choice(["L1", "L2"], n), split=np.where(d < pd.Timestamp("2023-07-01"), "TRAIN", "TEST"),
                             home_goals=hg, away_goals=ag, y=metrics.outcome(hg, ag), strength=x[:, 0], noise=x[:, 1], more_noise=x[:, 2]))

FOLDS = [("2021-07-01", "2022-07-01"), ("2022-07-01", "2023-07-01")]
BLOCKS = {"ratings": ["strength"], "other": ["noise", "more_noise"]}

def test_all_models_beat_the_base_rate_and_ignore_test_results():
    D = table(); run = lambda T: walk_forward.run(T, BLOCKS, ["strength"], folds=FOLDS, verbose=False)
    test, _, meta = run(D); y = D.y[D.split == "TEST"].values; prior = np.bincount(D.y[D.split == "TRAIN"], minlength=3) / (D.split == "TRAIN").sum()
    base = metrics.scores(np.tile(prior, (len(y), 1)), y)[0].mean()
    assert set(test) == {"mnl", "ologit", "goals", "gbm", "mlp", "ensemble"}
    for P in test.values(): assert np.allclose(P.sum(1), 1) and metrics.scores(P, y)[0].mean() < base
    E = D.copy(); m = E.split == "TEST"; E.loc[m, ["y", "home_goals", "away_goals"]] = E.loc[m, ["y", "home_goals", "away_goals"]].values[::-1]
    again, _, meta2 = run(E)
    assert meta == meta2 and all(np.array_equal(test[k], again[k]) for k in test)

def test_ordered_logit_gradient():
    rng = np.random.default_rng(0); X = rng.normal(size=(200, 4)); o = rng.integers(0, 3, 200); w = rng.normal(size=6) * .3
    assert check_grad(lambda v: models._ologit_nll(v, X, o, 5.)[0], lambda v: models._ologit_nll(v, X, o, 5.)[1], w) < 1e-3

def test_scoring_rules_on_a_known_case():
    ll, rps, br, acc = metrics.scores(np.array([[.5, .3, .2]]), np.array([0]))
    assert np.allclose([ll[0], rps[0], br[0], acc[0]], [np.log(2), (.25 + .04) / 2, .25 + .09 + .04, 1])

def test_bootstrap_interval_covers_the_mean():
    d, lo, hi = metrics.boot_diff(np.random.default_rng(0).normal(1, 1, 500), np.zeros(500)); assert lo < d < hi and lo > 0
