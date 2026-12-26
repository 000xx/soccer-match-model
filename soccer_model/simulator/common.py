"""Slice model: shared definitions."""
import numpy as np, pandas as pd
BIG5 = ["EPL", "La_Liga", "Serie_A", "Bundesliga", "Ligue_1"]
SRC = ["pen", "dfk", "corner", "setpiece", "fastbreak", "highregain", "cross", "longball", "settled"]
TRAIN_END = "2024-07-01"; TEST_END = "2026-03-01"          # TRAIN < 2024-07-01, TEST to 2026-02-28, BLIND after
COUNTS = ["sh_" + s for s in SRC] + ["corners_ns", "fouls", "yellows", "reds", "offsides", "own_goals_for"]

def load_slices(out):
    L = pd.concat([pd.read_parquet(f"{out}/slices_{c}.parquet") for c in BIG5], ignore_index=True)
    L["corners_ns"] = L.corners - L.corners_after_shot
    L["shots"] = L[["sh_" + s for s in SRC]].sum(axis=1); L["xg"] = L[["xg_" + s for s in SRC]].sum(axis=1)
    L["split"] = np.where(L.date < TRAIN_END, "TRAIN", np.where(L.date < TEST_END, "TEST", "BLIND"))
    return L

ERAS = ["2016-2017", "2020-2021"]      # last season of each earlier era; rates drift (fouls fell 15% over the period), the latest era is the reference
def era_of(season): return np.searchsorted(ERAS, np.asarray(season, str), side="left")      # 0, 1 = earlier eras, 2 = 2021/22 onwards

def design(blk, home, sd, md, comp, s_own, s_opp, era=None):
    """Feature matrix shared by fitting and simulation. All inputs are flat arrays of equal length."""
    n = len(blk); cols = [np.ones(n)]
    cols += [(blk == b).astype(float) for b in range(1, 20)]
    cols += [np.asarray(home, float)]
    sdc = np.clip(sd, -2, 2); cols += [(sdc == v).astype(float) for v in (-2, -1, 1, 2)]
    late = (blk >= 15).astype(float); cols += [(sdc < 0) * late, (sdc > 0) * late]
    mdc = np.clip(md, -1, 1); cols += [(mdc == -1).astype(float), (mdc == 1).astype(float)]
    cols += [(comp == i).astype(float) for i in range(1, 5)]
    cols += [np.asarray(s_own, float), np.asarray(s_opp, float)]
    era = np.full(n, 2) if era is None else np.asarray(era); cols += [(era == 0).astype(float), (era == 1).astype(float)]
    return np.column_stack(cols)
NAMES = ["const"] + [f"blk{b}" for b in range(1, 20)] + ["home", "sd-2", "sd-1", "sd+1", "sd+2", "trail_late", "lead_late", "men-1", "men+1"] + BIG5[1:] + ["s_own", "s_opp", "era_to_2016_17", "era_2017_21"]
