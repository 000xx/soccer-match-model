"""Scoring rules, calibration error and paired bootstrap intervals."""
import numpy as np

def outcome(hg, ag):
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))

def scores(P, y):
    P = np.clip(np.asarray(P, float), 1e-9, 1); P = P / P.sum(1, keepdims=True); y = np.asarray(y)
    n = len(y); Y = np.zeros_like(P); Y[np.arange(n), y] = 1
    ll = -np.log(P[np.arange(n), y])
    br = ((P - Y) ** 2).sum(1)
    cP = np.cumsum(P, 1)[:, :2]; cY = np.cumsum(Y, 1)[:, :2]
    rps = ((cP - cY) ** 2).sum(1) / 2
    acc = (P.argmax(1) == y).astype(float)
    return ll, rps, br, acc

def ece(P, y, bins=10):
    """mean over the 3 outcomes of expected calibration error (equal-count bins)."""
    P = np.asarray(P); y = np.asarray(y); out = []
    for k in range(3):
        p = P[:, k]; o = (y == k).astype(float)
        q = np.quantile(p, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, p, side='right') - 1, 0, bins - 1)
        e = 0
        for b in range(bins):
            m = idx == b
            if m.any(): e += m.mean() * abs(p[m].mean() - o[m].mean())
        out.append(e)
    return float(np.mean(out))

def summary(P, y):
    ll, rps, br, acc = scores(P, y)
    return dict(n=len(y), log_loss=ll.mean(), rps=rps.mean(), brier=br.mean(), accuracy=acc.mean(), ece=ece(P, y))

def boot_diff(a, b, clusters=None, B=1000, seed=0):
    """paired bootstrap of mean(a-b). a,b per-match losses. clusters: array of cluster labels (resample clusters)."""
    rng = np.random.default_rng(seed); d = np.asarray(a) - np.asarray(b); n = len(d)
    if clusters is None:
        idx = rng.integers(0, n, (B, n)); bs = d[idx].mean(1)
    else:
        codes, inv = np.unique(clusters, return_inverse=True); G = len(codes)
        s = np.bincount(inv, d, G); c = np.bincount(inv, None, G)
        W = rng.multinomial(G, np.ones(G) / G, size=B) if G < 5000 else None
        if W is None:
            ii = rng.integers(0, G, (B, G)); bs = s[ii].sum(1) / c[ii].sum(1)
        else:
            bs = (W @ s) / (W @ c)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def logit3(P):
    P = np.clip(P, 1e-6, 1)
    return np.column_stack([np.log(P[:, 0] / P[:, 1]), np.log(P[:, 2] / P[:, 1])])

def boot_team(a, b, home, away, B=1000, seed=0):
    """paired bootstrap of mean(a-b) resampling TEAMS: each match weighted by (count of home team) x (count of away team)."""
    rng = np.random.default_rng(seed); d = np.asarray(a) - np.asarray(b)
    teams, inv = np.unique(np.r_[home, away], return_inverse=True); n = len(d); hi, ai = inv[:n], inv[n:]
    W = rng.multinomial(len(teams), np.ones(len(teams)) / len(teams), size=B).astype(float)
    w = W[:, hi] * W[:, ai]
    bs = (w * d).sum(1) / np.maximum(w.sum(1), 1e-9)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
