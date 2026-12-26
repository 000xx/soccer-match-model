"""The five model types and the ensemble. Each fits on one frame and predicts another. Outcomes are 0 home win, 1 draw, 2 away win."""
import numpy as np, pandas as pd, warnings
from scipy.optimize import minimize
from scipy.special import expit, softmax
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.neural_network import MLPClassifier
import lightgbm as lgb
warnings.filterwarnings('ignore')

BOOST = 3.0      # rating columns are penalised less than the rest
BOOST_COLS = ['r_elo_lh','r_elo_la','r_gm_lh','r_gm_la','t_xgb_lh','t_xgb_la']
class Prep:
    """median impute + standardise (fit on the training frame), clip at +-5 sd, missing indicators per block."""
    def __init__(self, cols, blocks, boost=None):
        self.cols = cols; self.blocks = blocks; self.boost = boost if boost is not None else BOOST_COLS
    def fit(self, D):
        X = D[self.cols].astype(float)
        self.med = X.median().fillna(0); Z = X.fillna(self.med)
        self.mu = Z.mean(); self.sd = Z.std().replace(0, 1).fillna(1)
        self.ind = [b for b, cs in self.blocks.items() if D[cs].isna().any(axis=1).mean() > 0.005]
        return self
    def transform(self, D):
        X = D[self.cols].astype(float)
        Z = ((X.fillna(self.med) - self.mu) / self.sd).clip(-5, 5)
        if self.boost:   # rating columns get a lighter L2 penalty: scaled up before the (uniform) ridge penalty
            Z[[c for c in self.boost if c in Z.columns]] *= BOOST
        Z = Z.values
        I = np.column_stack([D[self.blocks[b]].isna().any(axis=1).values.astype(float) for b in self.ind]) if self.ind else np.zeros((len(D), 0))
        return np.column_stack([Z, I]).astype(np.float64)

def dummies(D, comps):
    return np.column_stack([(D.competition.values == c).astype(float) for c in comps[1:]]) if len(comps) > 1 else np.zeros((len(D), 0))

# ---------- ordered logit (away < draw < home), L2 on slopes
def _ologit_nll(w, X, o, l2):
    p = X.shape[1]; b = w[:p]; t1 = w[p]; dl = w[p + 1]; t2 = t1 + np.exp(dl)
    z = X @ b; F0 = expit(t1 - z); F1 = expit(t2 - z)
    p0 = F0; p1 = np.clip(F1 - F0, 1e-12, 1); p2 = 1 - F1
    P = np.where(o == 0, p0, np.where(o == 1, p1, p2)); P = np.clip(P, 1e-12, 1)
    nll = -np.log(P).sum() + 0.5 * l2 * b @ b
    g0 = F0 * (1 - F0); g1 = F1 * (1 - F1)
    dz = np.where(o == 0, -(1 - F0), np.where(o == 1, (g0 - g1) / p1, F1))      # d logP / dz
    dt1 = np.where(o == 0, g0 / np.clip(p0, 1e-12, 1), np.where(o == 1, (g1 - g0) / p1, -g1 / np.clip(p2, 1e-12, 1)))
    dd = np.where(o == 0, 0, np.where(o == 1, g1 / p1, -g1 / np.clip(p2, 1e-12, 1))) * np.exp(dl)
    grad = np.r_[-(X.T @ dz) + l2 * b, -dt1.sum(), -dd.sum()]
    return nll, grad

class OLogit:
    def __init__(self, l2=10.0): self.l2 = l2
    def fit(self, X, y, **k):
        o = 2 - y; w0 = np.r_[np.zeros(X.shape[1]), -0.3, np.log(0.6)]
        r = minimize(_ologit_nll, w0, args=(X, o, self.l2), jac=True, method='L-BFGS-B', options={'maxiter': 500})
        self.w = r.x; return self
    def predict_proba(self, X, **k):
        p = X.shape[1]; b = self.w[:p]; t1 = self.w[p]; t2 = t1 + np.exp(self.w[p + 1]); z = X @ b
        F0 = expit(t1 - z); F1 = expit(t2 - z)
        return np.column_stack([1 - F1, F1 - F0, F0])        # H, D, A

# ---------- goals model: Poisson regressions for home and away goals + Dixon-Coles correction
G = np.arange(11); LOW = np.tril(np.ones((11, 11)), -1).astype(bool)
def score_grid(lh, la, rho):
    M = poisson.pmf(G[None, :], lh[:, None])[:, :, None] * poisson.pmf(G[None, :], la[:, None])[:, None, :]
    M[:, 0, 0] *= 1 - lh * la * rho; M[:, 0, 1] *= 1 + lh * rho; M[:, 1, 0] *= 1 + la * rho; M[:, 1, 1] *= 1 - rho
    M = np.clip(M, 0, None); return M / M.sum((1, 2), keepdims=True)
def grid_1x2(M):
    pH = M[:, LOW].sum(1); pD = np.trace(M, axis1=1, axis2=2); return np.column_stack([pH, pD, 1 - pH - pD])
def grid_over(M, line=2.5):
    tot = G[:, None] + G[None, :]; return M[:, tot > line].sum(1)

class GoalsModel:
    def __init__(self, alpha=1e-3): self.alpha = alpha
    def fit(self, X, y, hg=None, ag=None, **k):
        self.mh = PoissonRegressor(alpha=self.alpha, max_iter=500).fit(X, np.minimum(hg, 10))
        self.ma = PoissonRegressor(alpha=self.alpha, max_iter=500).fit(X, np.minimum(ag, 10))
        lh, la = self.mh.predict(X), self.ma.predict(X); best = None
        hgc, agc = np.minimum(hg, 10).astype(int), np.minimum(ag, 10).astype(int)
        for rho in np.arange(-0.16, 0.061, 0.02):
            M = score_grid(lh, la, rho); ll = -np.log(M[np.arange(len(hg)), hgc, agc] + 1e-12).sum()
            if best is None or ll < best[0]: best = (ll, rho)
        self.rho = best[1]; return self
    def lambdas(self, X): return self.mh.predict(X), self.ma.predict(X)
    def predict_proba(self, X, **k):
        lh, la = self.lambdas(X); return grid_1x2(score_grid(lh, la, self.rho))

class MNL:
    def __init__(self, C=0.1): self.C = C
    def fit(self, X, y, **k): self.m = LogisticRegression(C=self.C, max_iter=3000).fit(X, y); return self
    def predict_proba(self, X, **k): return self.m.predict_proba(X)

class GBM:
    """LightGBM multiclass boosting FROM the rating baseline (init_score = base logits), small and regularised."""
    def __init__(self, leaves=7, rounds=None, lr=0.05): self.leaves = leaves; self.rounds = rounds; self.lr = lr
    def params(self):
        return dict(objective='multiclass', num_class=3, learning_rate=self.lr, num_leaves=self.leaves, min_data_in_leaf=200,
                    feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, num_threads=2, verbose=-1, seed=7)
    def fit(self, X, y, base=None, Xv=None, yv=None, basev=None, **k):
        d = lgb.Dataset(X, y, init_score=base.ravel(order='F') if base is not None else None, free_raw_data=False)
        if Xv is not None:
            dv = lgb.Dataset(Xv, yv, init_score=basev.ravel(order='F'), reference=d)
            self.b = lgb.train(self.params(), d, 600, valid_sets=[dv], callbacks=[lgb.early_stopping(60, verbose=False)])
            self.best = self.b.best_iteration
        else:
            self.b = lgb.train(self.params(), d, self.rounds); self.best = self.rounds
        return self
    def predict_proba(self, X, base=None, **k):
        raw = self.b.predict(X, num_iteration=self.best, raw_score=True)
        return softmax(raw + base, axis=1)

class MLP:
    def __init__(self, alpha=1.0, hidden=(32,)): self.alpha = alpha; self.hidden = hidden
    def fit(self, X, y, **k):
        self.ms = [MLPClassifier(self.hidden, alpha=self.alpha, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                                 max_iter=300, learning_rate_init=1e-3, random_state=s).fit(X, y) for s in (1, 2, 3)]
        return self
    def predict_proba(self, X, **k): return np.mean([m.predict_proba(X) for m in self.ms], 0)

def temp_fit(P, y):
    L = np.log(np.clip(P, 1e-9, 1)); best = (1e9, 1.0)
    for t in np.arange(0.7, 1.41, 0.01):
        Q = softmax(L / t, axis=1); ll = -np.log(Q[np.arange(len(y)), y]).mean()
        if ll < best[0]: best = (ll, t)
    return best[1]
def temp_apply(P, t): return softmax(np.log(np.clip(P, 1e-9, 1)) / t, axis=1)

def pool_fit(Ps, y):
    """log-linear pool weights (non-negative, sum to 1) fitted on out-of-fold predictions."""
    Ls = np.stack([np.log(np.clip(P, 1e-9, 1)) for P in Ps]); k = len(Ps)
    def f(v):
        w = softmax(v); Q = softmax(np.tensordot(w, Ls, 1), axis=1); return -np.log(Q[np.arange(len(y)), y]).mean()
    r = minimize(f, np.zeros(k), method='Nelder-Mead', options={'maxiter': 2000, 'xatol': 1e-4, 'fatol': 1e-7})
    return softmax(r.x)
def pool_apply(Ps, w):
    Ls = np.stack([np.log(np.clip(P, 1e-9, 1)) for P in Ps]); return softmax(np.tensordot(w, Ls, 1), axis=1)
