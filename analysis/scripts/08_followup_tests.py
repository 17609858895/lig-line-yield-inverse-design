"""Follow-up tests run when the framework was re-examined.

A  Fixed-exponent laws: is R = k (P/v)^-2 and W = k v^-1/2 as good as free fits and as the 24-model benchmark?
B  Budget-equivalent design: the same number of printed lines spent on few blocks x 5 lines or many blocks x 1 line.
C  One-session calibration: does the mean offset of the direct-validation blocks improve the inverse picks in the same sheet?
D  Leakage across model families: random line split versus setting-grouped split.
E  Joint bootstrap draws of the scaling exponents (for the exponent-plane panel).
F  Residual of the laws along the energy-density axis (is there an up-turn next to the ablation boundary?).
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import sys, json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, FunctionTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, log_loss
from xgboost import XGBRegressor
from common import load, repeated_group_folds, FEATS, RES
from models import JointModel, HierGP, phys, energy_density_U

warnings.filterwarnings("ignore")
A, B1, B2, E, ext = load()
A["block"] = A.gid + "_b" + A.batch.astype(str); ext["block"] = ext.src + "_" + ext.gid
A["pos"] = ((A.idx - 1) % 5 + 1).astype(int)
ok = A[A.Q == 1].reset_index(drop=True)
ext_ok = ext[ext.Q == 1].reset_index(drop=True)
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))


# ---------------------------------------------------------------- A: fixed-exponent laws
def design(d, kind):
    lp, lv, D = np.log(d.P.values), np.log(d.v.values), d.D.values
    one = np.ones(len(d))
    if kind == "R: k(P/v)^-2  [1 constant]":      return one[:, None], -2 * (lp - lv)
    if kind == "R: k(P/v)^a  [2]":                return np.column_stack([one, lp - lv]), 0
    if kind == "R: k v^b  [2]":                   return np.column_stack([one, lv]), 0
    if kind == "R: free P, v  [3]":               return np.column_stack([one, lp, lv]), 0
    if kind == "R: free P, v, D, D^2  [5]":       return np.column_stack([one, lp, lv, D, D ** 2]), 0
    if kind == "W: k v^-1/2  [1 constant]":       return one[:, None], -0.5 * lv
    if kind == "W: k v^-1/2 P^a  [2]":            return np.column_stack([one, lp]), -0.5 * lv
    if kind == "W: k(P/v)^a  [2]":                return np.column_stack([one, lp - lv]), 0
    if kind == "W: free P, v  [3]":               return np.column_stack([one, lp, lv]), 0
    if kind == "W: free P, v, D, D^2  [5]":       return np.column_stack([one, lp, lv, D, D ** 2]), 0
    raise KeyError(kind)


LAWS = {"R": ["R: k(P/v)^-2  [1 constant]", "R: k(P/v)^a  [2]", "R: k v^b  [2]", "R: free P, v  [3]", "R: free P, v, D, D^2  [5]"],
        "W": ["W: k v^-1/2  [1 constant]", "W: k v^-1/2 P^a  [2]", "W: k(P/v)^a  [2]", "W: free P, v  [3]", "W: free P, v, D, D^2  [5]"]}


def law_fit_predict(tr, te, tgt, kind):
    Ftr, off_tr = design(tr, kind); Fte, off_te = design(te, kind)
    b = np.linalg.lstsq(Ftr, np.log(tr[tgt].values) - off_tr, rcond=None)[0]
    return Fte @ b + off_te, b


def run_laws():
    rows = []
    for tgt in ["R", "W"]:
        y = np.log(ok[tgt].values)
        for kind in LAWS[tgt]:
            oof = np.zeros((5, len(ok)))
            for r, k, itr, ite in repeated_group_folds(ok.gid.values, 5, 5):
                oof[r, ite], _ = law_fit_predict(ok.iloc[itr], ok.iloc[ite], tgt, kind)
            r2 = [r2_score(y, oof[r]) for r in range(5)]; rm = [rmse(y - oof[r]) for r in range(5)]
            pe, b = law_fit_predict(ok, ext_ok, tgt, kind)
            ye = np.log(ext_ok[tgt].values)
            rows.append({"target": tgt, "law": kind, "n_par": len(b), "cv_R2_log": np.mean(r2), "cv_RMSE_log": np.mean(rm), "cv_RMSE_sd": np.std(rm),
                         "ext_R2_log": r2_score(ye, pe), "ext_RMSE_log": rmse(ye - pe), "ext_bias_log": float(np.mean(ye - pe)), "coef": json.dumps([round(float(x), 4) for x in b])})
    df = pd.DataFrame(rows); df.to_csv(RES / "fixed_exponent_laws.csv", index=False)
    print(df.drop(columns="coef").round(3).to_string(index=False)); print(df[["law", "coef"]].to_string(index=False))


# ---------------------------------------------------------------- B: budget-equivalent design
def budget_job(rep, fold, itr, ite, m, k, seed):
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    tr, te = A.iloc[itr], A.iloc[ite]
    blocks = tr.block.unique()
    pick = rng.choice(blocks, min(m, len(blocks)), replace=False)
    sub = tr[tr.block.isin(pick)]
    sub = sub.groupby("block", group_keys=False).apply(lambda d: d.sample(min(k, len(d)), random_state=int(rng.integers(1e9))))
    out = {"rep": rep, "fold": fold, "m": int(len(pick)), "k": k, "n_lines": len(sub), "n_ok": int((sub.Q == 1).sum())}
    try:
        if (sub.Q == 1).sum() < 6 or sub[sub.Q == 1].block.nunique() < 5:
            raise ValueError("too few conductive lines")
        jm = JointModel().fit(sub)
        teo = te[te.Q == 1]
        bm = teo.groupby("block").agg(P=("P", "first"), v=("v", "first"), D=("D", "first"), lR=("R", lambda s: np.log(s).mean()), lW=("W", lambda s: np.log(s).mean()))
        pr = jm.predict(bm[FEATS].values)
        out.update({"rmse_lnR": rmse(bm.lR.values - pr["lnR"]), "rmse_lnW": rmse(bm.lW.values - pr["lnW"]),
                    "logloss_Q": float(log_loss(te.Q.values, np.clip(jm.win_.predict_proba(te[FEATS].values), 1e-6, 1 - 1e-6), labels=[0, 1]))})
    except Exception as ex:        # too little data for a fit: recorded, not hidden
        out.update({"rmse_lnR": np.nan, "rmse_lnW": np.nan, "logloss_Q": np.nan, "error": str(ex)[:60]})
    return out


def run_budget():
    jobs = []
    for r, f, itr, ite in repeated_group_folds(A.gid.values, 5, 5):
        for m in (8, 16, 24, 40, 60, 80):
            for k in (1, 2, 5):
                jobs.append((r, f, itr, ite, m, k, 1000 * r + 100 * f + m + k))
    res = pd.DataFrame(Parallel(n_jobs=6)(delayed(budget_job)(*j) for j in jobs))
    res.to_csv(RES / "budget_design_raw.csv", index=False)
    g = res.groupby(["m", "k"]).agg(n_lines=("n_lines", "mean"), rmse_lnR=("rmse_lnR", "mean"), rmse_lnR_sd=("rmse_lnR", "std"), rmse_lnW=("rmse_lnW", "mean"),
                                    rmse_lnW_sd=("rmse_lnW", "std"), logloss_Q=("logloss_Q", "mean"), logloss_Q_sd=("logloss_Q", "std"),
                                    failed_fits=("rmse_lnR", lambda s: int(s.isna().sum())), n=("rep", "size")).reset_index()
    g.to_csv(RES / "budget_design.csv", index=False); print(g.round(3).to_string(index=False))
    # paired equal-budget contrasts (same fold, same number of printed lines)
    piv = res.pivot_table(index=["rep", "fold"], columns=["m", "k"], values=["rmse_lnR", "rmse_lnW", "logloss_Q"])
    rows = []
    for (m5, m1) in [(8, 40), (16, 80)]:
        for met in ["rmse_lnR", "rmse_lnW", "logloss_Q"]:
            d = (piv[(met, m5, 5)] - piv[(met, m1, 1)]).dropna().values
            rep_mean = pd.Series(d).groupby(np.arange(len(d)) // 5).mean().values
            rows.append({"budget_lines": m5 * 5, "contrast": f"{m5} blocks x 5 lines minus {m1} blocks x 1 line", "metric": met, "mean_diff": d.mean(),
                         "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "share_folds_positive": float((d > 0).mean()), "n_folds": len(d),
                         "ratio": float(piv[(met, m5, 5)].mean() / piv[(met, m1, 1)].mean())})
    eq = pd.DataFrame(rows); eq.to_csv(RES / "budget_design_equal_budget.csv", index=False); print(eq.round(3).to_string(index=False))


# ---------------------------------------------------------------- C: one-session calibration
def realized(d, Rt, Wt, tr_, tw_):
    return float(((d.Q == 1) & (np.abs(d.R / Rt - 1) <= tr_) & (np.abs(d.W / Wt - 1) <= tw_)).mean())


def run_session():
    jm = JointModel().fit(A)
    def block_res(df):
        c = df[df.Q == 1]
        bm = c.groupby("block").agg(P=("P", "first"), v=("v", "first"), D=("D", "first"), lR=("R", lambda s: np.log(s).mean()), lW=("W", lambda s: np.log(s).mean()))
        pr = jm.predict(bm[FEATS].values); bm["rR"] = bm.lR - pr["lnR"]; bm["rW"] = bm.lW - pr["lnW"]; bm["U"] = energy_density_U(bm[FEATS].values)
        return bm
    rd, ri, re_ = block_res(ext[ext.src == "B_direct"]), block_res(ext[ext.src == "B_inverse"]), block_res(ext[ext.src == "E"])
    out = {"n_direct_blocks": len(rd)}
    for nm, r in [("direct", rd), ("inverse", ri), ("E", re_)]:
        for t in ["rR", "rW"]:
            out[f"{nm}_{t}_mean"] = float(r[t].mean()); out[f"{nm}_{t}_se"] = float(r[t].std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else np.nan
    dR, dW = rd.rR.mean(), rd.rW.mean()
    out.update({"inverse_block_RMSE_lnR_before": rmse(ri.rR), "inverse_block_RMSE_lnR_after": rmse(ri.rR - dR),
                "inverse_block_RMSE_lnW_before": rmse(ri.rW), "inverse_block_RMSE_lnW_after": rmse(ri.rW - dW)})
    # re-ranking among the settings printed for the inverse test (sheet B inverse + demonstrator)
    T = pd.concat([B2.assign(set_id=B2.gid), E.assign(set_id="E_" + E.gid)])
    pool = [(sid, d) for sid, d in T.groupby("set_id", sort=False)]
    Xp = np.array([d[FEATS].iloc[0].values for _, d in pool], float); pr = jm.predict(Xp)
    prc = {**pr, "lnR": pr["lnR"] + dR, "lnW": pr["lnW"] + dW}
    rows = []
    for (tr_, tw_) in [(0.2, 0.15), (0.3, 0.2), (0.5, 0.25)]:
        for sid, d in pool:
            Rt, Wt = d.R_set.iloc[0], d.W_set.iloc[0]
            real = np.array([realized(dd, Rt, Wt, tr_, tw_) for _, dd in pool])
            i0 = int(np.argmax(jm.spec_yield(Xp, Rt, Wt, tr_, tw_, pr=pr))); i1 = int(np.argmax(jm.spec_yield(Xp, Rt, Wt, tr_, tw_, pr=prc)))
            own = [j for j, (s, _) in enumerate(pool) if s == sid][0]
            rows.append({"tolR": tr_, "target": sid, "hit_network": real[own], "hit_pos": real[i0], "hit_pos_calibrated": real[i1], "hit_oracle": real.max(),
                         "pos_at_network": float(jm.spec_yield(Xp[[own]], Rt, Wt, tr_, tw_)[0]),
                         "pos_at_network_calibrated": float(jm.spec_yield(Xp[[own]], Rt, Wt, tr_, tw_, pr={k: (v[[own]] if not isinstance(v, dict) else {a: b[[own]] for a, b in v.items()}) for k, v in prc.items()})[0])})
    S = pd.DataFrame(rows); S.to_csv(RES / "session_calibration_targets.csv", index=False)
    summ = S.groupby("tolR")[["hit_network", "hit_pos", "hit_pos_calibrated", "hit_oracle", "pos_at_network", "pos_at_network_calibrated"]].mean()
    rng = np.random.default_rng(0)
    for tr_, d in S.groupby("tolR"):
        dd = (d.hit_pos_calibrated - d.hit_network).values; bs = [rng.choice(dd, len(dd)).mean() for _ in range(10000)]
        summ.loc[tr_, "calibrated_minus_network"] = dd.mean(); summ.loc[tr_, "lo"] = np.percentile(bs, 2.5); summ.loc[tr_, "hi"] = np.percentile(bs, 97.5)
    summ.to_csv(RES / "session_calibration_summary.csv"); json.dump(out, open(RES / "session_calibration.json", "w"), indent=1)
    print(json.dumps(out, indent=1)); print(summ.round(3).to_string())
    print(pd.concat([rd.assign(src="direct"), ri.assign(src="inverse"), re_.assign(src="E")])[["src", "P", "v", "D", "U", "rR", "rW"]].round(3).to_string())


# ---------------------------------------------------------------- D: leakage across model families
LEAK = {
    "Power law": make_pipeline(FunctionTransformer(phys), LinearRegression()),
    "Poly2-Ridge": make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(1.0)),
    "SVR": make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.05)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(5)),
    "Random forest": RandomForestRegressor(400, min_samples_leaf=3, random_state=0, n_jobs=1),
    "ExtraTrees": ExtraTreesRegressor(400, min_samples_leaf=3, random_state=0, n_jobs=1),
    "XGBoost": XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, min_child_weight=3, reg_lambda=2, random_state=0, verbosity=0, n_jobs=1),
    "MLP": make_pipeline(StandardScaler(), MLPRegressor((32, 32), alpha=1e-2, max_iter=3000, random_state=0)),
}


def leak_job(name, tgt, split, rep):
    warnings.filterwarnings("ignore")
    X, y = ok[FEATS].values, np.log(ok[tgt].values); p = np.zeros(len(ok))
    if split == "random":
        folds = [(a, b) for a, b in KFold(5, shuffle=True, random_state=rep).split(X)]
    else:
        folds = [(a, b) for _, _, a, b in repeated_group_folds(ok.gid.values, 5, 1, seed=rep)]
    for itr, ite in folds:
        p[ite] = clone(LEAK[name]).fit(X[itr], y[itr]).predict(X[ite])
    return {"model": name, "target": tgt, "split": split, "rep": rep, "R2_log": r2_score(y, p), "RMSE_log": rmse(y - p)}


def run_leak():
    res = pd.DataFrame(Parallel(n_jobs=6)(delayed(leak_job)(n, t, s, r) for n in LEAK for t in ["R", "W"] for s in ["random", "grouped"] for r in range(5)))
    res.to_csv(RES / "leakage_models_raw.csv", index=False)
    g = res.groupby(["target", "model", "split"]).agg(R2=("R2_log", "mean"), R2_sd=("R2_log", "std"), RMSE=("RMSE_log", "mean")).reset_index()
    g.to_csv(RES / "leakage_models.csv", index=False)
    print(g.pivot_table(index=["target", "model"], columns="split", values=["R2", "RMSE"]).round(3).to_string())


# ---------------------------------------------------------------- E: bootstrap draws of the exponents
def run_boot(n_boot=4000):
    F = np.column_stack([np.ones(len(ok)), np.log(ok.P), np.log(ok.v), ok.D, ok.D ** 2])
    Y = np.column_stack([np.log(ok.R), np.log(ok.W), np.log(ok.R) + np.log(ok.W)])
    gids = ok.gid.values; ug = np.unique(gids); idx = {g: np.where(gids == g)[0] for g in ug}
    rng = np.random.default_rng(0); draws = np.zeros((n_boot, 3, 2))
    for b in range(n_boot):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        coef = np.linalg.lstsq(F[ii], Y[ii], rcond=None)[0]
        draws[b] = coef[1:3].T
    est = np.linalg.lstsq(F, Y, rcond=None)[0][1:3].T
    np.savez(RES / "scaling_boot_draws.npz", draws=draws, est=est, targets=np.array(["lnR", "lnW", "lnRs"]))
    for i, t in enumerate(["lnR", "lnW", "lnRs"]):
        a, bv = draws[:, i, 0], draws[:, i, 1]
        print(t, "alpha_P %.3f [%.3f, %.3f]  beta_v %.3f [%.3f, %.3f]  sum [%.3f, %.3f]" % (est[i, 0], *np.percentile(a, [2.5, 97.5]), est[i, 1], *np.percentile(bv, [2.5, 97.5]), *np.percentile(a + bv, [2.5, 97.5])))
    print("resistance: share of draws with alpha_P < -2: %.3f ; beta_v > 2: %.3f" % ((draws[:, 0, 0] < -2).mean(), (draws[:, 0, 1] > 2).mean()))
    print("corr(ln P, ln v) in sheet A conductive lines %.3f ; in the authors' validation lines %.3f" % (
        np.corrcoef(np.log(ok.P), np.log(ok.v))[0, 1], np.corrcoef(np.log(ext_ok.P), np.log(ext_ok.v))[0, 1]))
    print("width: share of draws with beta_v < -0.5: %.3f ; alpha_P <= 0: %.4f" % ((draws[:, 1, 1] < -0.5).mean(), (draws[:, 1, 0] <= 0).mean()))


# ---------------------------------------------------------------- F: residual along the energy-density axis
def run_resid():
    rows = []
    for tgt in ["R", "W"]:
        oof = np.zeros((5, len(ok)))
        for r, k, itr, ite in repeated_group_folds(ok.gid.values, 5, 5):
            oof[r, ite], _ = law_fit_predict(ok.iloc[itr], ok.iloc[ite], tgt, LAWS[tgt][-1])
        res = np.log(ok[tgt].values) - oof.mean(0)
        U = energy_density_U(ok[FEATS].values)
        bins = pd.qcut(U, 8)
        t = pd.DataFrame({"U": U, "res": res, "gid": ok.gid.values, "bin": bins}).groupby("bin", observed=True).agg(U=("U", "median"), res=("res", "mean"), n=("res", "size"), n_set=("gid", "nunique")).reset_index(drop=True)
        t["target"] = tgt; rows.append(t)
    df = pd.concat(rows); df.to_csv(RES / "law_residual_vs_U.csv", index=False); print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["laws", "boot", "resid", "session", "leak", "budget"]
    for t in todo:
        print("\n==========", t)
        {"laws": run_laws, "boot": run_boot, "resid": run_resid, "session": run_session, "leak": run_leak, "budget": run_budget}[t]()
