"""Online Poisson attack and defence ratings learned from a mix of goals and expected goals (xG).

Strictly causal: all predictions of a day are computed from the state before any update of that day. Input: one row per match,
sorted by kickoff, with columns kickoff, competition, team_id (home), opp_id (away), team_league, opp_league, neutral_venue,
gf, ga, xg and xg_opp."""
import math
import numpy as np, pandas as pd
from scipy.stats import poisson

RHO = -0.04
# chosen on training matches only; w is the weight on goals, 1-w the weight on xG
TUNED = dict(k=0.025, lam=0.05, off=-0.05); W_GOALS = 0.35

def prep(h):
    teams = pd.Index(pd.unique(pd.concat([h.team_id, h.opp_id])))
    comps = pd.Index(h.competition.unique())
    leagues = pd.Index(pd.unique(pd.concat([h.team_league, h.opp_league]).fillna('NA')))
    P = dict(
        hi=teams.get_indexer(h.team_id), ai=teams.get_indexer(h.opp_id),
        ci=comps.get_indexer(h.competition),
        hl=leagues.get_indexer(h.team_league.fillna('NA')), al=leagues.get_indexer(h.opp_league.fillna('NA')),
        day=((h.kickoff - pd.Timestamp('1960-01-01')).dt.days).values,
        neutral=(h.neutral_venue.fillna(False).astype(bool)).values,
        nT=len(teams), nC=len(comps), nL=len(leagues), teams=teams)
    return P

def target(h, kind, w=1.0):
    """kind: 'blend' (w*goals+(1-w)*xG, goals where xG missing), 'xg', 'shots', 'box'"""
    if kind == 'blend':
        yh = np.where(h.xg.notna(), w*h.gf + (1-w)*h.xg, h.gf).astype(float)
        ya = np.where(h.xg_opp.notna(), w*h.ga + (1-w)*h.xg_opp, h.ga).astype(float)
    else:
        col = {'xg':'xg','shots':'shots','box':'box'}[kind]
        yh = h[col].values.astype(float); ya = h[col+'_opp'].values.astype(float)
        bad = np.isnan(yh) | np.isnan(ya)
        yh[bad] = np.nan; ya[bad] = np.nan
    return yh, ya

def run(P, yh, ya, k=0.05, lam=0.2, off=-0.1, kc=0.01, kh=0.005, gap=75, h0=0.25, y0=1.35):
    nT = P['nT']
    A = np.full(nT, np.nan); D = np.full(nT, np.nan); last = np.full(nT, -10**6); lg = np.full(nT, -1)
    C = {}; H = {}
    members = {}
    n = len(yh)
    mh = np.empty(n); ma = np.empty(n); ah = np.empty(n); dh = np.empty(n); aa = np.empty(n); da = np.empty(n)
    hi, ai, ci, hl, al, day, neu = P['hi'], P['ai'], P['ci'], P['hl'], P['al'], P['day'], P['neutral']
    lgmean_cache = {}
    def lmean(L):
        s = members.get(L)
        if not s: return 0.0, 0.0
        xs = [A[t] for t in s]; ys = [D[t] for t in s]
        return sum(xs)/len(xs), sum(ys)/len(ys)
    i = 0
    ysum = 0.0; ycnt = 0   # running mean of the target over EARLIER matches only (initial level of a new competition)
    while i < n:
        j = i
        d0 = day[i]
        while j < n and day[j] == d0: j += 1
        # pre-match states for the day
        for m in range(i, j):
            for t, L in ((hi[m], hl[m]), (ai[m], al[m])):
                if np.isnan(A[t]):
                    a0, d0_ = lmean(L)
                    A[t] = a0 + off; D[t] = d0_ + off
                elif day[m] - last[t] > gap:
                    a0, d0_ = lmean(L)
                    A[t] += lam*(a0 - A[t]); D[t] += lam*(d0_ - D[t])
                    last[t] = day[m]
                if lg[t] != L:
                    if lg[t] >= 0 and lg[t] in members: members[lg[t]].discard(t)
                    members.setdefault(L, set()).add(t); lg[t] = L
            c = C.get(ci[m]);
            if c is None: c = math.log(max(ysum/ycnt if ycnt > 0 else y0, 0.1)); C[ci[m]] = c; H[ci[m]] = h0
            hh = 0.0 if neu[m] else H[ci[m]]
            mh[m] = math.exp(c + hh/2 + A[hi[m]] - D[ai[m]])
            ma[m] = math.exp(c - hh/2 + A[ai[m]] - D[hi[m]])
            ah[m] = A[hi[m]]; dh[m] = D[hi[m]]; aa[m] = A[ai[m]]; da[m] = D[ai[m]]
        for m in range(i, j):
            if yh[m] != yh[m] or ya[m] != ya[m]:
                last[hi[m]] = day[m]; last[ai[m]] = day[m]; continue
            rh = yh[m] - mh[m]; ra = ya[m] - ma[m]
            A[hi[m]] += k*rh; D[ai[m]] -= k*rh
            A[ai[m]] += k*ra; D[hi[m]] -= k*ra
            C[ci[m]] += kc*(rh + ra)/2
            if not neu[m]: H[ci[m]] += kh*(rh - ra)
            last[hi[m]] = day[m]; last[ai[m]] = day[m]
            ysum += yh[m] + ya[m]; ycnt += 2
        i = j
    return dict(mu_h=mh, mu_a=ma, att_h=ah, def_h=dh, att_a=aa, def_a=da)

def dc_probs(mh, ma, rho=RHO, maxg=10):
    g = np.arange(maxg+1)
    ph = poisson.pmf(g[None,:], mh[:,None]); pa = poisson.pmf(g[None,:], ma[:,None])
    M = ph[:,:,None]*pa[:,None,:]
    # Dixon-Coles correction
    M[:,0,0] *= 1 - mh*ma*rho; M[:,0,1] *= 1 + mh*rho; M[:,1,0] *= 1 + ma*rho; M[:,1,1] *= 1 - rho
    tri_h = np.tril(np.ones((maxg+1,maxg+1)), -1)  # home goals > away goals : index [h,a] h>a
    pH = (M*tri_h[None]).sum((1,2)); pD = np.trace(M, axis1=1, axis2=2); pA = (M*tri_h.T[None]).sum((1,2))
    S = pH+pD+pA
    return np.c_[pH/S, pD/S, pA/S]
