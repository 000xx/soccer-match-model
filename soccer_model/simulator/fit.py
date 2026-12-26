"""Slice model, Stages B to D: rates by game state and team strength, the shot tree, and the links between stats.
    python -m soccer_model.simulator.fit <out_dir>
Fitted on TRAIN only (kickoff before 2024-07-01). Writes <out>/model.npz and model.json, and prints the link estimates."""
import sys, os, json, numpy as np, pandas as pd, statsmodels.api as sm
from soccer_model.simulator import common as C
out = sys.argv[1]; L = C.load_slices(out); R = pd.read_parquet(f"{out}/ratings.parquet")[["match_id", "s_h", "s_a"]].set_index("match_id")
L["s_own"] = np.where(L.home, R.s_h.reindex(L.match_id).values, R.s_a.reindex(L.match_id).values)
L["s_opp"] = np.where(L.home, R.s_a.reindex(L.match_id).values, R.s_h.reindex(L.match_id).values)
L["comp_i"] = L.competition.map({c: i for i, c in enumerate(C.BIG5)}).values
L = L[(L.len > 0) & (L.season > "2012-2013")].reset_index(drop=True)            # first season is rating burn-in
X = C.design(L.blk.values, L.home.values, L.score_diff.values, L.men_diff.values, L.comp_i.values, L.s_own.values, L.s_opp.values, C.era_of(L.season.values))
tr = (L.split == "TRAIN").values; off = np.log(L.len.values)
def poisson_fit(y, X, off, iters=30):
    """Poisson regression with log link and offset by Newton steps (statsmodels ran out of memory on a million rows)."""
    b = np.zeros(X.shape[1]); b[0] = np.log(y.sum() / np.exp(off).sum())
    for _ in range(iters):
        mu = np.exp(X @ b + off); g = X.T @ (y - mu); H = (X * mu[:, None]).T @ X
        step = np.linalg.solve(H + 1e-8 * np.eye(len(b)), g); b += step
        if np.abs(step).max() < 1e-8: break
    return b
B = {}; MU = {}; Xt = X[tr]; ot = off[tr]
for k in C.COUNTS:
    p = poisson_fit(L[k].values[tr].astype(float), Xt, ot); B[k] = p; MU[k] = np.exp(X @ p + off)
    print(f"{k:16s} mean/blk {L[k].values[tr].mean():.4f} home {p[20]:+.3f} sd-1 {p[22]:+.3f} sd+1 {p[23]:+.3f} trailLate {p[25]:+.3f} leadLate {p[26]:+.3f} men-1 {p[27]:+.3f} men+1 {p[28]:+.3f} s_own {p[33]:+.3f} s_opp {p[34]:+.3f}", flush=True)
# ---------- shot tree, from TRAIN shots
S = pd.concat([pd.read_parquet(f"{out}/shots_{c}.parquet") for c in C.BIG5], ignore_index=True)
key = L.set_index(["match_id", "home", "blk"])[["s_own", "s_opp", "split", "score_diff", "men_diff"]]
S = S.join(key, on=["match_id", "home", "blk"], how="inner"); S = S[S.xg.notna()]; S["era"] = C.era_of(S.season.values); St = S[S.split == "TRAIN"]
qx = lambda d: np.column_stack([np.ones(len(d)), d.s_own, d.s_opp, d.score_diff < 0, d.score_diff > 0, d.men_diff < 0, d.men_diff > 0, d.era == 0, d.era == 1]).astype(float)
tree = {}; qpar = {}
for s in C.SRC:
    d = St[St.source == s]; g = (d.result == "goal").values
    q = sm.GLM(d.xg.values, qx(d), family=sm.families.Poisson()).fit()           # mean chance quality against strength and game state
    f = sm.GLM(g.astype(float), np.column_stack([np.ones(len(d)), d.s_own.values, d.era == 0, d.era == 1]).astype(float), family=sm.families.Poisson(), offset=np.log(d.xg.clip(1e-4).values)).fit()   # goals against expected goals
    ng = d[~g]; qpar[s] = list(q.params)
    tree[s] = dict(n=int(len(d)), xg_mean=float(d.xg.mean()), q_const=float(q.params[0]), q_own=float(q.params[1]), q_opp=float(q.params[2]), q_trail=float(q.params[3]), q_lead=float(q.params[4]), q_mendown=float(q.params[5]), q_menup=float(q.params[6]), fin_const=float(f.params[0]), fin_own=float(f.params[1]),
                   p_saved=float((ng.result == "saved").mean()), p_blocked=float((ng.result == "blocked").mean()),
                   corner_saved=float(ng[ng.result == "saved"].corner_after.mean()), corner_blocked=float(ng[ng.result == "blocked"].corner_after.mean()), corner_off=float(ng[ng.result == "off"].corner_after.mean()))
    print(s, {k: round(v, 3) for k, v in tree[s].items()})
xgpool = {s: np.sort(St[St.source == s].xg.values.astype("float32")) for s in C.SRC}
# ---------- stoppage lengths: the last two TRAIN seasons, by league
rec = L[(L.season >= "2022-2023") & tr & L.home]
stop = {c: {b: rec[(rec.competition == c) & (rec.blk == b)].len.values.astype("float32") for b in (9, 19)} for c in C.BIG5}
# ---------- links: scaled covariances of residuals within a match (TRAIN)
grp = {"shots": ["sh_" + s for s in C.SRC if s != "pen"], "corners": ["corners_ns"], "fouls": ["fouls"], "yellows": ["yellows"], "offsides": ["offsides"]}
T = L[tr].copy(); K = list(grp) + ["xg"]
for g, cols in grp.items():
    T["x_" + g] = T[cols].sum(axis=1).values; T["m_" + g] = np.sum([MU[c][tr] for c in cols], axis=0)
Lq = L.assign(era=C.era_of(L.season.values)); QX = qx(Lq)[tr]
T["x_xg"] = T[["xg_" + s for s in C.SRC if s != "pen"]].sum(axis=1).values
T["m_xg"] = np.sum([MU["sh_" + s][tr] * np.exp(QX @ np.array(qpar[s])) for s in C.SRC if s != "pen"], axis=0)
full = T.groupby("match_id").size(); T = T[T.match_id.isin(full.index[full == 40])].sort_values(["match_id", "home", "blk"])
nm = T.match_id.nunique(); x = T[["x_" + g for g in K]].values.reshape(nm, 2, 20, len(K)); mu = T[["m_" + g for g in K]].values.reshape(nm, 2, 20, len(K)); r = x - mu
def ratio(num, den): return num / den
ein = lambda a, b, s: np.einsum(s, a, b)
same_blk = ein(r, r, "mtbk,mtbl->kl"); den_sb = ein(mu, mu, "mtbk,mtbl->kl")
Sr, Sm = r.sum(2), mu.sum(2)
diff_blk = ein(Sr, Sr, "mtk,mtl->kl") - same_blk; den_db = ein(Sm, Sm, "mtk,mtl->kl") - den_sb
diag_fix = np.diag(mu.sum((0, 1, 2))); diag_fix[-1, -1] = 0.0          # (not meaningful for expected goals, which is not a count)                                           # Poisson variance sits on the same-type, same-block diagonal
V_sb = (same_blk - diag_fix) / den_sb; V_match = diff_blk / den_db
xs = np.einsum("mbk,mbl->kl", r[:, 0], r[:, 1]); xden = np.einsum("mbk,mbl->kl", mu[:, 0], mu[:, 1])
xd = np.einsum("mk,ml->kl", Sr[:, 0], Sr[:, 1]) - xs; xdden = np.einsum("mk,ml->kl", Sm[:, 0], Sm[:, 1]) - xden
X_sb = xs / xden; X_match = xd / xdden
lag = np.einsum("mtbk,mtbl->kl", r[:, :, :-1], r[:, :, 1:]) / np.einsum("mtbk,mtbl->kl", mu[:, :, :-1], mu[:, :, 1:])
pd.set_option("display.width", 200)
for n, v in [("same team, whole match (match-day effect)", V_match), ("same team, same block, extra over match (pressure)", V_sb - V_match), ("same team, next block, extra over match", lag - V_match),
             ("other team, whole match", X_match), ("other team, same block, extra over match", X_sb - X_match)]:
    print("\n" + n + "  (home rows x away cols for the cross-team tables)"); print(pd.DataFrame(v, K, K).round(3).to_string())
# ---------- dead time after a goal: other events in a block against the number of goals in that block (TRAIN)
D = L[tr].copy(); D["g_blk"] = D.groupby(["match_id", "blk"]).goals.transform("sum").clip(upper=2); D["oth"] = D.shots - D.goals_shot
rat = pd.DataFrame({k: (D[k] / D.groupby("blk")[k].transform("mean")).groupby(D.g_blk).mean() for k in ["oth", "fouls", "corners_ns"]})
print("\nother events per block relative to normal, by goals in the block"); print(rat.round(3).to_string())
dead_c0 = float(rat.loc[0].mean()); dead_rho = float(1 - (rat.loc[1] / rat.loc[0]).mean())
i = {g: j for j, g in enumerate(K)}; sI, cI, fI, yI, oI = i["shots"], i["corners"], i["fouls"], i["yellows"], i["offsides"]
from scipy.optimize import least_squares
VB, XB = V_sb - V_match, X_sb - X_match
def res(a):   # one territory factor per block: a team's shots and corners load +a, the opponent's load -a
    return [np.exp(a[0] * a[1]) - 1 - VB[sI, cI], np.exp(a[1] * a[1]) - 1 - VB[cI, cI], np.exp(-a[0] * a[0]) - 1 - XB[sI, sI],
            np.exp(-a[1] * a[1]) - 1 - XB[cI, cI], np.exp(-a[0] * a[1]) - 1 - (XB[sI, cI] + XB[cI, sI]) / 2]
a = least_squares(res, [0.4, 0.5]).x
vc = V_match[sI, cI]; rho = float(np.clip(np.mean([X_match[sI, sI], X_match[cI, cI], X_match[sI, cI], X_match[cI, sI]]) / vc, -0.95, 0.95))
mf, my = mu[..., fI], mu[..., yI]; rf = r[..., fI]
foul_disp = float(1 + ((rf ** 2 - mf).sum() / (mf ** 2).sum() - V_match[fI, fI]) * (mf ** 2).sum() / mf.sum())      # block-level variance / mean for fouls
phi = float(np.clip(VB[fI, yI] * (mf * my).sum() / (foul_disp * my.sum()), 0, 1))                                   # share of yellows that come with a foul in the same block
xI = i["xg"]; q_day = float(np.clip(V_match[sI, xI] / V_match[sI, sI] - 1, -1, 0.5))      # how chance quality moves when a team's shot volume is up on the day (negative: more shots, worse shots)
fit = dict(dead_c0=dead_c0, dead_rho=dead_rho, q_day=q_day, terr_shots=float(a[0]), terr_corners=float(a[1]), day_var=float(vc), day_rho=rho, extra_shots=float(max(V_match[sI, sI] - vc, 0)), extra_corners=float(max(V_match[cI, cI] - vc, 0)),
           foul_shared=float(max(X_match[fI, fI], 0)), foul_team=float(max(V_match[fI, fI] - X_match[fI, fI], 0)), card_shared=float(max(X_match[yI, yI], 0)),
           offside_team=float(max(V_match[oI, oI], 0)), foul_disp=foul_disp, yellow_from_foul=phi)
print("\nlink parameters", {k: round(v, 3) for k, v in fit.items()})
links = dict(types=K, fit=fit, V_match=V_match.tolist(), V_block=(V_sb - V_match).tolist(), V_lag=(lag - V_match).tolist(), X_match=X_match.tolist(), X_block=(X_sb - X_match).tolist(), matches=int(nm))
np.savez(f"{out}/model.npz", **{"beta_" + k: v for k, v in B.items()}, **{"xg_" + s: v for s, v in xgpool.items()}, **{f"stop_{c}_{b}": v for c in stop for b, v in stop[c].items()})
json.dump(dict(names=C.NAMES, counts=C.COUNTS, tree=tree, links=links, train_end=C.TRAIN_END, rows_train=int(tr.sum())), open(f"{out}/model.json", "w"), indent=1)
