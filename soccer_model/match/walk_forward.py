"""Walk-forward tuning, calibration and stacking inside the training period, then one final fit and one prediction of the test period.

The table has one row per match: match_id, kickoff_date, competition, split ("TRAIN" or "TEST"), y (0 home win, 1 draw, 2 away win),
home_goals, away_goals, and the feature columns. TEST rows never influence a setting, a temperature or an ensemble weight."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from .metrics import scores
from .models import *

FOLDS = [('2020-07-01','2021-07-01'), ('2021-07-01','2022-07-01'), ('2022-07-01','2023-07-01'), ('2023-07-01','2024-07-01')]
GRID = {'mnl': [dict(C=c) for c in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)], 'ologit': [dict(l2=v) for v in (300, 3000, 30000)],
        'goals': [dict(alpha=a) for a in (3e-3, 1e-2, 3e-2, 1e-1, 3e-1)], 'gbm': [dict(leaves=4), dict(leaves=8)], 'mlp': [dict(alpha=a) for a in (1.0, 3.0)]}
CLS = {'mnl': MNL, 'ologit': OLogit, 'goals': GoalsModel, 'gbm': GBM, 'mlp': MLP}

def design(D, cols, prep, comps):
    return np.column_stack([prep.transform(D), dummies(D, comps)])

def base_logits(Dtr, Dte_list, comps, cols):
    """recalibrated rating blend (MNL on Elo/goals-model logits + league terms): init score for boosting."""
    p = Prep(cols, {}).fit(Dtr)
    m = LogisticRegression(C=1.0, max_iter=3000).fit(design(Dtr, cols, p, comps), Dtr.y.values)
    return [np.log(np.clip(m.predict_proba(design(D, cols, p, comps)), 1e-9, 1)) for D in [Dtr] + Dte_list]

def fit_pred(cname, prm, Dtr, Dte, cols, comps, blocks, rounds=None, early=False, rating_cols=()):
    prep = Prep(cols, blocks).fit(Dtr); Xtr = design(Dtr, cols, prep, comps); Xte = design(Dte, cols, prep, comps)
    kw = dict(hg=Dtr.home_goals.values, ag=Dtr.away_goals.values)
    extra = {}
    if cname == 'gbm':
        btr, bte = base_logits(Dtr, [Dte], comps, list(rating_cols))
        m = GBM(leaves=prm['leaves'], rounds=rounds)
        if early: m.fit(Xtr, Dtr.y.values, base=btr, Xv=Xte, yv=Dte.y.values, basev=bte)
        else: m.fit(Xtr, Dtr.y.values, base=btr)
        P = m.predict_proba(Xte, base=bte); extra['best'] = m.best
    else:
        m = CLS[cname](**prm).fit(Xtr, Dtr.y.values, **kw); P = m.predict_proba(Xte)
        if cname == 'goals':
            extra['lam'] = np.column_stack(m.lambdas(Xte)); extra['rho'] = m.rho
    return P, m, prep, extra

def run(D, blocks, rating_cols, classes=None, folds=FOLDS, verbose=True):
    """blocks: {family name: [feature columns]}. rating_cols: the columns the boosting model starts from.
    Returns (TEST probabilities by model, TRAIN out-of-fold probabilities by model, settings chosen)."""
    classes = classes or list(CLS)
    TR = D[D.split == 'TRAIN'].reset_index(drop=True); TE = D[D.split == 'TEST'].reset_index(drop=True)
    cols = list(dict.fromkeys(c for cs in blocks.values() for c in cs)); comps = sorted(TR.competition.unique())
    vmask = [((TR.kickoff_date >= a) & (TR.kickoff_date < b)).values for a, b in folds]
    oof_idx = np.flatnonzero(np.any(vmask, 0)); y_oof = TR.y.values[oof_idx]; oof, test, meta = {}, {}, {}
    fp = lambda *a, **k: fit_pred(*a, cols, comps, blocks, rating_cols=rating_cols, **k)
    for cname in classes:
        res = []
        for prm in GRID[cname]:
            O = np.zeros((len(TR), 3)); rounds = None
            if cname == 'gbm':   # pass 1: early stopping per fold picks the number of rounds; pass 2: refit with the median
                bests = [fp(cname, prm, TR[TR.kickoff_date < a], TR[vm], early=True)[3]['best'] for (a, b), vm in zip(folds, vmask)]
                rounds = int(max(20, np.median(bests)))
            for (a, b), vm in zip(folds, vmask): O[vm] = fp(cname, prm, TR[TR.kickoff_date < a], TR[vm], rounds=rounds)[0]
            res.append((scores(O[oof_idx], y_oof)[0].mean(), prm, rounds, O))
        ll, prm, rounds, O = min(res, key=lambda r: r[0]); t = temp_fit(O[oof_idx], y_oof)
        oof[cname] = temp_apply(O[oof_idx], t); test[cname] = temp_apply(fp(cname, prm, TR, TE, rounds=rounds)[0], t)
        meta[cname] = dict(params=prm, rounds=rounds, temperature=t, oof_log_loss=ll)
        if verbose: print(f'{cname} {prm} rounds={rounds} T={t:.2f} OOF={ll:.5f}', flush=True)
    if len(classes) > 1:
        w = pool_fit([oof[c] for c in classes], y_oof); meta['ensemble'] = dict(weights=dict(zip(classes, w.round(4).tolist())))
        oof['ensemble'] = pool_apply([oof[c] for c in classes], w); test['ensemble'] = pool_apply([test[c] for c in classes], w)
        meta['ensemble']['oof_log_loss'] = scores(oof['ensemble'], y_oof)[0].mean()
    return test, oof, meta
