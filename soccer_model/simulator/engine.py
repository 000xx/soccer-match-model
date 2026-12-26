"""Slice model: the simulation engine. simulate() runs N simulated games for each of M matches at once and can start
from any block and score (in-play). All rates come from model.npz / model.json written by fit.py."""
import json, numpy as np
from soccer_model.simulator import common as C

QS = ["q_trail", "q_lead", "q_mendown", "q_menup"]

class Model:
    def __init__(self, out, calibrated=True):
        z = np.load(f"{out}/model.npz"); J = json.load(open(f"{out}/model.json"))
        self.beta = {k: z["beta_" + k] for k in C.COUNTS}; self.xg = {s: z["xg_" + s] for s in C.SRC}
        self.stop = {(c, b): z[f"stop_{c}_{b}"] for c in C.BIG5 for b in (9, 19)}; self.tree = J["tree"]; self.link = J["links"]["fit"]
        import os
        if calibrated and os.path.exists(f"{out}/calib.json"):      # game-state terms corrected by calibrate.py
            K = json.load(open(f"{out}/calib.json"))
            for k, v in K["beta_state"].items(): self.beta[k] = self.beta[k].copy(); self.beta[k][21:29] = v
            for x in C.SRC:
                if x != "pen":
                    for j, n in enumerate(QS): self.tree[x][n] = K["q_state"][x][j]

    def lp(self, k, b, home, sd, md, comp, s_own, s_opp):
        """Log rate per minute; same arithmetic as common.design. sd, md are (M,N) integer arrays; the rest are per match."""
        be = self.beta[k]; per_match = be[0] + (be[b] if b > 0 else 0.0) + be[20] * home + np.where(comp > 0, be[28 + comp], 0.0) + be[33] * s_own + be[34] * s_opp
        sdc = np.clip(sd, -2, 2); sd_tab = np.array([be[21], be[22], 0.0, be[23], be[24]])
        if b >= 15: sd_tab = sd_tab + np.array([be[25], be[25], 0.0, be[26], be[26]])
        md_tab = np.array([be[27], 0.0, be[28]])
        return per_match[:, None] + sd_tab[sdc + 2] + md_tab[np.clip(md, -1, 1) + 1]

def _with_beta(mod, beta):
    import copy; m = copy.copy(mod); m.beta = beta; return m

STATS = ["goals", "shots", "sot", "corners", "fouls", "yellows", "reds", "offsides"]

def simulate(mod, comp, s_h, s_a, N=2000, seed=0, links=True, start_blk=0, goals0=(0, 0), reds0=(0, 0), by_source=False, record=None, beta=None, style=None):
    """comp: array of league indices (order of common.BIG5); s_h, s_a: pre-match strength of each side (attack minus the opponent's defence).
    Returns a dict of arrays shaped (M, N, 2) with index 0 = home, 1 = away. links=False draws every count independently (for comparison).
    start_blk, goals0, reds0 start every simulated game from a live state (in-play).
    style: optional dict {count name: array (M, 2)} of team-tendency multipliers, plus "q_adj" (M, 2) for chance quality."""
    rng = np.random.default_rng(seed); comp = np.asarray(comp); s = [np.asarray(s_h, float), np.asarray(s_a, float)]; M = len(comp); sh = (M, N); F = mod.link
    if beta is not None: mod = _with_beta(mod, beta)
    tot = {k: np.zeros((M, N, 2), np.int16) for k in STATS}; tot["goals"][..., 0] += goals0[0]; tot["goals"][..., 1] += goals0[1]; tot["reds"][..., 0] += reds0[0]; tot["reds"][..., 1] += reds0[1]
    tot["xg"] = np.zeros((M, N, 2), np.float32); tot["goals_h1"] = np.zeros((M, N, 2), np.int16)
    if by_source: tot["src_shots"] = {x: np.zeros((M, N, 2), np.int16) for x in C.SRC}; tot["src_goals"] = {x: np.zeros((M, N, 2), np.int16) for x in C.SRC}
    ln = lambda var, size: np.exp(rng.normal(0, np.sqrt(var), size) - var / 2) if var > 0 else np.ones(size)
    one = np.ones(sh)
    if links:   # match-day effects: one draw per simulated game
        z1 = rng.normal(size=sh); z2 = F["day_rho"] * z1 + np.sqrt(1 - F["day_rho"] ** 2) * rng.normal(size=sh); sd_ = np.sqrt(F["day_var"])
        day = [np.exp(sd_ * z1 - F["day_var"] / 2), np.exp(sd_ * z2 - F["day_var"] / 2)]
        m_sh = [day[t] * ln(F["extra_shots"], sh) for t in (0, 1)]; m_co = [day[t] * ln(F["extra_corners"], sh) for t in (0, 1)]
        ref = ln(F["foul_shared"], sh); m_fo = [ref * ln(F["foul_team"], sh) for t in (0, 1)]; card = ln(F["card_shared"], sh); m_of = [ln(F["offside_team"], sh) for t in (0, 1)]
        vs = F["day_var"] + F["extra_shots"]; qnorm = np.exp(vs * (1 + F["q_day"]) * F["q_day"] / 2); c0, rho = F["dead_c0"], F["dead_rho"]
    else:
        m_sh = m_co = m_fo = m_of = [one, one]; card = one; qnorm = 1.0; c0, rho = 1.0, 0.0
    for b in range(start_blk, 20):
        if b in (9, 19):
            L = np.empty(sh, np.float32)
            for ci, cn in enumerate(C.BIG5):
                mk = comp == ci
                if mk.any(): L[mk] = rng.choice(mod.stop[(cn, b)], size=(int(mk.sum()), N))
        else: L = 5.0
        g = tot["goals"]; rd = tot["reds"]; u = rng.normal(size=sh) if links else 0.0; D = [None, None]
        for t in (0, 1):      # both sides are drawn from the state at the start of the block
            o = 1 - t; sd = g[..., t].astype(int) - g[..., o]; md = rd[..., o].astype(int) - rd[..., t]; sign = 1.0 if t == 0 else -1.0
            sm = (lambda k: style[k][:, t][:, None] if k in style else 1.0) if style else (lambda k: 1.0)
            mu = lambda k: np.exp(mod.lp(k, b, 1.0 - t, sd, md, comp, s[t], s[o])) * L * c0 * sm(k)
            terr_s = np.exp(sign * F["terr_shots"] * u - F["terr_shots"] ** 2 / 2) if links else 1.0
            terr_c = np.exp(sign * F["terr_corners"] * u - F["terr_corners"] ** 2 / 2) if links else 1.0
            d = dict(sd=sd, md=md, n={}, g={}, saved=np.zeros(sh, np.int16), cor_shot=np.zeros(sh, np.int16), xg_goal=np.zeros(sh, np.float32), xg_other=np.zeros(sh, np.float32))
            for x in C.SRC:
                n = rng.poisson(mu("sh_" + x) * (1.0 if x == "pen" else m_sh[t] * terr_s)); tr = mod.tree[x]; pool = mod.xg[x]; gx = np.zeros(sh, np.int16)
                qm = np.exp(tr["q_const"] + tr["q_own"] * s[t] + tr["q_opp"] * s[o])[:, None] * np.exp(tr["q_trail"] * (sd < 0) + tr["q_lead"] * (sd > 0) + tr["q_mendown"] * (md < 0) + tr["q_menup"] * (md > 0))
                if style and x != "pen": qm = qm * style["q_adj"][:, t][:, None]
                if links and x != "pen": qm = qm * m_sh[t] ** F["q_day"] / qnorm          # on a high-volume day the extra shots are worse ones
                fin = np.exp(tr["fin_const"] + tr["fin_own"] * s[t]) * (0.99 if links else 1.0)      # 0.99: see the dead-time note in fit.py
                cb = tr["corner_blocked"] if tr["corner_blocked"] == tr["corner_blocked"] else 0.0
                for j in range(int(n.max())):
                    act = n > j; cnt = int(act.sum())
                    if cnt == 0: break
                    mi = np.nonzero(act)[0]; xg = np.minimum(pool[rng.integers(0, len(pool), cnt)] / tr["xg_mean"] * qm[act], 0.97)
                    isg = rng.random(cnt) < np.minimum(xg * fin[mi], 0.98); r2 = rng.random(cnt); sv = ~isg & (r2 < tr["p_saved"]); bl = ~isg & ~sv & (r2 < tr["p_saved"] + tr["p_blocked"])
                    pc = np.where(isg, 0.0, np.where(sv, tr["corner_saved"], np.where(bl, cb, tr["corner_off"])))
                    gx[act] += isg; d["saved"][act] += sv; d["cor_shot"][act] += rng.random(cnt) < pc; d["xg_goal"][act] += xg * isg; d["xg_other"][act] += xg * ~isg
                d["n"][x] = n; d["g"][x] = gx
            d["og"] = rng.poisson(mu("own_goals_for") / c0); d["cor_ns"] = rng.poisson(mu("corners_ns") * m_co[t] * terr_c)
            mf = mu("fouls") * m_fo[t]; my = mu("yellows") * card
            if links:
                nt = np.maximum(np.ceil(mf / (1 - F["foul_disp"])), 1); d["fouls"] = rng.binomial(nt.astype(int), np.minimum(mf / nt, 1.0))
                d["yel"] = rng.binomial(d["fouls"], np.minimum(F["yellow_from_foul"] * my / mf, 1.0)) + rng.poisson((1 - F["yellow_from_foul"]) * my)
            else: d["fouls"] = rng.poisson(mf); d["yel"] = rng.poisson(my)
            d["reds"] = rng.poisson(mu("reds") / c0); d["off"] = rng.poisson(mu("offsides") * m_of[t]); D[t] = d
        gs = [sum(D[t]["g"].values()) for t in (0, 1)]
        if links:   # dead time: every goal in the block removes a share rho of the block's other events, and of any later goal
            G = gs[0] + gs[1] + D[0]["og"] + D[1]["og"]; keep = (1 - rho) ** G; multi = G >= 2
            if multi.any():
                idx = np.nonzero(multi); Gm = (gs[0] + gs[1])[idx]; rem = rng.binomial(np.maximum(Gm - 1, 0), rho); r0 = np.minimum(rng.binomial(rem, np.where(Gm > 0, gs[0][idx] / np.maximum(Gm, 1), 0.0)), gs[0][idx]); r1 = np.minimum(rem - r0, gs[1][idx])
                for t, r_ in ((0, r0), (1, r1)):
                    left = r_.copy()
                    for x in C.SRC:      # take the removed goals out of the sources that scored them
                        take = np.minimum(D[t]["g"][x][idx], left); D[t]["g"][x][idx] -= take.astype(np.int16); D[t]["n"][x][idx] -= take; left -= take
                gs = [sum(D[t]["g"].values()) for t in (0, 1)]
            thin = lambda v: rng.binomial(v, keep)
        for t in (0, 1):
            d = D[t]; shots = np.zeros(sh, np.int64)
            for x in C.SRC:
                if links: d["n"][x] = d["g"][x] + thin(d["n"][x] - d["g"][x])
                shots += d["n"][x]
                if by_source: tot["src_shots"][x][..., t] += d["n"][x].astype(np.int16); tot["src_goals"][x][..., t] += d["g"][x]
            if links:
                for k in ("saved", "cor_shot", "cor_ns", "fouls", "yel", "off"): d[k] = thin(d[k])
                d["xg_other"] = d["xg_other"] * keep
            goals = gs[t] + d["og"]; xg_b = d["xg_goal"] + d["xg_other"]
            tot["goals"][..., t] += goals.astype(np.int16); tot["shots"][..., t] += shots.astype(np.int16); tot["sot"][..., t] += (gs[t] + d["saved"]).astype(np.int16)
            tot["corners"][..., t] += (d["cor_ns"] + d["cor_shot"]).astype(np.int16); tot["fouls"][..., t] += d["fouls"].astype(np.int16); tot["yellows"][..., t] += d["yel"].astype(np.int16)
            tot["reds"][..., t] += d["reds"].astype(np.int16); tot["offsides"][..., t] += d["off"].astype(np.int16); tot["xg"][..., t] += xg_b
            if b <= 9: tot["goals_h1"][..., t] += goals.astype(np.int16)
            if record is not None:
                record.append(dict(blk=b, home=1 - t, sd=d["sd"], md=d["md"], len=L, corners_ns=d["cor_ns"], fouls=d["fouls"], yellows=d["yel"], reds=d["reds"], xg=xg_b, goals=goals, **{"sh_" + x: d["n"][x] for x in C.SRC}))
    return tot
