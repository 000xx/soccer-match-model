"""Slice model: walk-forward team strength from match expected goals (the 'team total' baseline).
    python -m soccer_model.simulator.ratings <out_dir>
Each match gets the two teams' attack and defence ratings as they stood BEFORE kickoff. Settings are chosen on TRAIN only.
Writes <out>/ratings.parquet (one row per match), ratings_current.parquet and ratings_meta.json."""
import sys, json, itertools, numpy as np, pandas as pd
from soccer_model.simulator import common as C
out = sys.argv[1]; L = C.load_slices(out)
M = L.groupby(["competition", "season", "match_id", "date", "home", "team_id"], observed=True).agg(xg=("xg", "sum"), g=("goals", "sum")).reset_index()
H = M[M.home].drop(columns="home").rename(columns={"team_id": "h", "xg": "xg_h", "g": "g_h"}); A = M[~M.home][["match_id", "team_id", "xg", "g"]].rename(columns={"team_id": "a", "xg": "xg_a", "g": "g_a"})
G = H.merge(A, on="match_id").sort_values(["date", "match_id"]).reset_index(drop=True)

def run(G, k, w, promo, carry):
    att, de, seen, last = {}, {}, {}, {}
    mu = {}; n = len(G); o = np.zeros((n, 6))
    lg = G.groupby("competition").apply(lambda d: np.log((d.xg_h.mean() + d.xg_a.mean()) / 2)).to_dict()       # replaced below by a running mean
    cnt = {c: [0.0, 0.0, 0.0] for c in lg}                                                                    # running sums: home target, away target, matches
    for i, r in enumerate(G.itertuples(index=False)):
        c = r.competition
        for t in (r.h, r.a):
            if t not in att: att[t] = -promo if len(seen.get(c, ())) >= 18 else 0.0; de[t] = att[t]; seen.setdefault(c, set()).add(t)
            elif last[t] != r.season: att[t] *= carry; de[t] *= carry
            last[t] = r.season
        s = cnt[c]; base = np.log((s[0] + s[1] + 27.0) / (2 * s[2] + 20.0)); hfa = 0.5 * np.log((s[0] + 15.0) / (s[1] + 12.0))
        eh = np.exp(base + hfa + att[r.h] - de[r.a]); ea = np.exp(base - hfa + att[r.a] - de[r.h])
        o[i] = (att[r.h], de[r.h], att[r.a], de[r.a], eh, ea)
        th = w * r.xg_h + (1 - w) * r.g_h; ta = w * r.xg_a + (1 - w) * r.g_a
        att[r.h] += k * (th - eh); de[r.a] -= k * (th - eh); att[r.a] += k * (ta - ea); de[r.h] -= k * (ta - ea)
        s[0] += th; s[1] += ta; s[2] += 1
    cur = pd.DataFrame({"team_id": list(att), "att": [att[t] for t in att], "def": [de[t] for t in att], "last_season": [last[t] for t in att]})
    return o, cur

tr = (G.date < C.TRAIN_END).values & (G.season > "2013-2014").values          # first two seasons are burn-in
best = None; rows = []
for k, w, promo, carry in itertools.product([0.015, 0.02, 0.025, 0.03, 0.04], [1.0, 0.7, 0.5], [0.15, 0.3], [1.0]):
    o, _ = run(G, k, w, promo, carry); eh, ea = o[tr, 4], o[tr, 5]
    dev = np.mean(eh - G.g_h.values[tr] * np.log(eh) + ea - G.g_a.values[tr] * np.log(ea))      # Poisson loss of GOALS given the forecast
    rows.append((k, w, promo, carry, dev))
    if best is None or dev < best[-1]: best = (k, w, promo, carry, dev)
k, w, promo, carry, dev = best; o, cur = run(G, k, w, promo, carry)
cur.to_parquet(f"{out}/ratings_current.parquet", index=False)      # each team's rating after its latest match, for upcoming fixtures
for j, n in enumerate(["att_h", "def_h", "att_a", "def_a", "exp_h", "exp_a"]): G[n] = o[:, j]
G["s_h"] = G.att_h - G.def_a; G["s_a"] = G.att_a - G.def_h
G.to_parquet(f"{out}/ratings.parquet", index=False)
json.dump(dict(k=k, xg_weight=w, promoted_penalty=promo, season_carry=carry, train_goal_loss=dev, grid=rows), open(f"{out}/ratings_meta.json", "w"), indent=1)
print("chosen", best); print(pd.DataFrame(rows, columns=["k", "w", "promo", "carry", "loss"]).sort_values("loss").head(6).to_string())
print(G[["s_h", "s_a"]].describe().round(3).T)
