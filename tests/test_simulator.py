"""Simulator checks with made-up parameters."""
import numpy as np, pytest
from soccer_model.simulator import common as C, engine as E


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0); m = E.Model.__new__(E.Model); per_min = dict(fouls=.12, yellows=.02, reds=.001, offsides=.02, corners_ns=.03, own_goals_for=.0003)
    m.beta = {}
    for k in C.COUNTS:
        b = rng.normal(0, .02, 37); b[0] = np.log(per_min.get(k, .015 if k != "sh_pen" else .0015)); b[33], b[34] = .5, -.3; m.beta[k] = b
    m.xg = {s: np.full(5, .1) if s != "pen" else np.full(5, .78) for s in C.SRC}; m.stop = {(c, b): np.array([3., 5.]) for c in C.BIG5 for b in (9, 19)}
    leaf = dict(q_const=0., q_own=0., q_opp=0., q_trail=0., q_lead=0., q_mendown=0., q_menup=0., fin_const=0., fin_own=0., p_saved=.3, p_blocked=.3, corner_saved=.2, corner_blocked=.3, corner_off=.05)
    m.tree = {s: dict(leaf, xg_mean=float(m.xg[s].mean())) for s in C.SRC}
    m.link = dict(dead_c0=1.02, dead_rho=.1, q_day=-.1, terr_shots=.3, terr_corners=.4, day_var=.03, day_rho=-.4, extra_shots=.01, extra_corners=.01, foul_shared=.01, foul_team=.01, card_shared=.05, offside_team=.05, foul_disp=.9, yellow_from_foul=.6)
    return m

def test_engine_rate_matches_the_fitted_design_matrix(model):
    rng = np.random.default_rng(1); M, N = 7, 5; comp = rng.integers(0, 5, M); so, sp = rng.normal(0, .3, (2, M))
    for b in (0, 3, 9, 15, 19):
        for home in (0., 1.):
            sd, md = rng.integers(-3, 4, (M, N)), rng.integers(-2, 3, (M, N))
            X = C.design(np.full(M * N, b), np.full(M * N, home), sd.ravel(), md.ravel(), np.repeat(comp, N), np.repeat(so, N), np.repeat(sp, N))
            for k in C.COUNTS: assert np.allclose((X @ model.beta[k]).reshape(M, N), model.lp(k, b, home, sd, md, comp, so, sp))

def test_stronger_team_wins_more_and_live_state_carries_over(model):
    r = E.simulate(model, [0, 0], [0., .8], [0., -.8], N=3000); g = r["goals"]; win = (g[..., 0] > g[..., 1]).mean(1)
    assert win[1] > win[0] + .1
    live = E.simulate(model, [0], [0.], [0.], N=500, start_blk=12, goals0=(2, 1))["goals"]
    assert live[..., 0].min() >= 2 and live[..., 1].min() >= 1

def test_same_seed_same_games(model):
    a, b = (E.simulate(model, [1], [.1], [0.], N=200, seed=4) for _ in range(2)); assert all(np.array_equal(a[k], b[k]) for k in E.STATS)
