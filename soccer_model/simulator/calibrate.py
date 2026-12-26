"""Slice model: correct the game-state terms for double counting.
The rates by score and player advantage are fitted on real blocks, where the side in front is, on average, the side having the
better day. The engine adds its own match-day effect, so using those terms unchanged counts part of that twice (the leading side
scored about 8% too often). Fix: simulate TRAIN matches, fit the same regressions on the simulated blocks, and move each
game-state term by (real - simulated). Repeat until they agree.
    python -m soccer_model.simulator.calibrate <out_dir> [rounds]
Uses TRAIN matches only. Writes <out>/calib.json, which engine.Model picks up."""
import sys, os, json, numpy as np, pandas as pd
from soccer_model.simulator import common as C, engine as E
out = sys.argv[1]; rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
if os.path.exists(f"{out}/calib.json"): os.remove(f"{out}/calib.json")
L = C.load_slices(out); R = pd.read_parquet(f"{out}/ratings.parquet"); mod = E.Model(out, calibrated=False)
G = R[(R.date < C.TRAIN_END) & (R.season >= "2021-2022")].copy(); G["comp_i"] = G.competition.map({c: i for i, c in enumerate(C.BIG5)})
SHOTK = [k for k in C.COUNTS if k.startswith("sh_")] + ["corners_ns"]; NP = [x for x in C.SRC if x != "pen"]
def pfit(y, X, off):
    b = np.zeros(X.shape[1]); b[0] = np.log(y.sum() / np.exp(off).sum())
    for _ in range(40):
        mu = np.exp(X @ b + off); st = np.linalg.solve((X * mu[:, None]).T @ X + 1e-8 * np.eye(len(b)), X.T @ (y - mu)); b += st
        if np.abs(st).max() < 1e-9: break
    return b
def fits(D):
    X = C.design(D.blk.values, D.home.values, D.sd.values, D.md.values, D.comp_i.values, D.s_own.values, D.s_opp.values)[:, :35]; off = np.log(D.len.values)
    cnt = {k: pfit(D[k].values.astype(float), X, off)[21:29] for k in SHOTK}
    d = D[(D.shots_np > 0) & (D.sh_pen == 0)]; Q = np.column_stack([np.ones(len(d)), d.s_own, d.s_opp, d.sd < 0, d.sd > 0, d.md < 0, d.md > 0]).astype(float)
    return cnt, pfit(d.xg_np.values.astype(float), Q, np.log(d.shots_np.values))[3:7]
real = L[L.match_id.isin(G.match_id) & (L.len > 0)].copy(); key = G.set_index("match_id")
real["sd"] = real.score_diff; real["md"] = real.men_diff; real["comp_i"] = key.comp_i.reindex(real.match_id).values
real["s_own"] = np.where(real.home, key.s_h.reindex(real.match_id).values, key.s_a.reindex(real.match_id).values); real["s_opp"] = np.where(real.home, key.s_a.reindex(real.match_id).values, key.s_h.reindex(real.match_id).values)
real["shots_np"] = real[["sh_" + x for x in NP]].sum(axis=1); real["xg_np"] = real[["xg_" + x for x in NP]].sum(axis=1); rc, rq = fits(real)
rc = {k: mod.beta[k][21:29].copy() for k in SHOTK}          # target for the counts: the full-TRAIN estimates the engine is meant to reproduce
beta = {k: v.copy() for k, v in mod.beta.items()}; qs = {x: [mod.tree[x][n] for n in E.QS] for x in NP}; log = []
def simframe(seed):
    for x in NP:
        for j, n in enumerate(E.QS): mod.tree[x][n] = qs[x][j]
    rec = []; E.simulate(mod, G.comp_i.values, G.s_h.values, G.s_a.values, N=12, seed=seed, record=rec, beta=beta); M, N = rec[0]["sd"].shape; parts = []
    for r in rec:
        t = 0 if r["home"] == 1 else 1; so, sp = (G.s_h.values, G.s_a.values) if t == 0 else (G.s_a.values, G.s_h.values)
        d = dict(blk=r["blk"], home=r["home"], sd=r["sd"].ravel(), md=r["md"].ravel(), len=np.broadcast_to(r["len"], (M, N)).ravel(), comp_i=np.repeat(G.comp_i.values, N), s_own=np.repeat(so, N), s_opp=np.repeat(sp, N),
                 corners_ns=r["corners_ns"].ravel(), xg_np=(r["xg"] - 0).ravel(), **{"sh_" + x: r["sh_" + x].ravel() for x in C.SRC})
        parts.append(pd.DataFrame(d))
    D = pd.concat(parts, ignore_index=True); D["shots_np"] = D[["sh_" + x for x in NP]].sum(axis=1)
    return D[D.len > 0]
for it in range(rounds + 1):
    sc, sq = fits(simframe(100 + it))
    gap_c = float(np.mean([np.abs(rc[k] - sc[k]).mean() for k in SHOTK])); gap_q = float(np.abs(rq - sq).mean()); log.append((it, round(gap_c, 4), round(gap_q, 4)))
    print("round", it, "mean gap in game-state terms: counts", round(gap_c, 4), "quality", round(gap_q, 4), flush=True)
    if it == rounds: break
    for k in SHOTK: beta[k] = beta[k].copy(); beta[k][21:29] += 0.8 * (rc[k] - sc[k])
    for x in NP: qs[x] = [qs[x][j] + 0.8 * (rq[j] - sq[j]) for j in range(4)]
json.dump(dict(beta_state={k: beta[k][21:29].tolist() for k in SHOTK}, q_state=qs, rounds=log, note="game-state terms after matching simulated to real TRAIN blocks, 2021/22 to 2023/24"), open(f"{out}/calib.json", "w"), indent=1)
