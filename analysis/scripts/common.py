"""Shared data loading, grouping and metrics for the KIT LIG analysis."""
import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
FEATS = ["P", "v", "D"]


def setting_id(df):
    return (df.P.round(3).astype(str) + "_" + df.v.round(3).astype(str) + "_" + df.D.round(3).astype(str))


def load():
    A = pd.read_csv(DATA / "A.csv")
    A["batch"] = np.where(A.idx <= 200, 1, 2)
    A["src"] = "A"
    B1 = pd.read_csv(DATA / "B_direct.csv"); B1["src"] = "B_direct"
    B2 = pd.read_csv(DATA / "B_inverse.csv"); B2["src"] = "B_inverse"
    E = pd.read_csv(DATA / "E.csv"); E["src"] = "E"
    for d in (A, B1, B2, E):
        d["gid"] = setting_id(d)
        d["LED"] = d.P / d.v
    ext = pd.concat([B1, B2, E], ignore_index=True)
    return A, B1, B2, E, ext


def failure_side(df, led_split=0.13):
    """under / ok / over. Failed lines are assigned by linear energy density;
    the failed-line LED distribution has an empty gap between 0.096 and 0.16 J/mm."""
    side = np.where(df.Q == 1, "ok", np.where(df.LED < led_split, "under", "over"))
    return pd.Series(side, index=df.index)


def repeated_group_folds(groups, n_splits=5, n_repeats=5, seed=0):
    """Yield (repeat, fold, train_idx, test_idx); groups never straddle folds."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + r)
        perm = rng.permutation(uniq)
        chunks = np.array_split(perm, n_splits)
        for k, ch in enumerate(chunks):
            te = np.isin(groups, ch)
            yield r, k, np.where(~te)[0], np.where(te)[0]


def reg_metrics(y, p, log_space=True):
    """y, p are natural-log values when log_space=True."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    out = {"R2_log": r2_score(y, p), "RMSE_log": float(np.sqrt(np.mean((y - p) ** 2))),
           "MAE_log": float(np.mean(np.abs(y - p)))}
    if log_space:
        yo, po = np.exp(y), np.exp(p)
        out.update({"R2": r2_score(yo, po), "RMSE": float(np.sqrt(np.mean((yo - po) ** 2))),
                    "MAPE": float(np.mean(np.abs(yo - po) / yo) * 100)})
    return out
