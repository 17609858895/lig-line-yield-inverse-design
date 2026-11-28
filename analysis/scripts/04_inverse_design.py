"""Probability-of-specification (PoS) inverse design.

A  Retrospective pool benchmark: in every grouped fold the model has never seen the
   held-out settings (plus the authors' 21 validation/demonstrator settings).  Each
   held-out setting defines a target (its measured R, W); every strategy must pick a
   setting from the unseen pool; the pick is scored with the lines actually measured there.
B  Reliability of the predicted PoS over all (target, candidate) pairs.
C  The authors' own 11 inverse targets (sheet B inverse + demonstrator), model fitted on sheet A only.
D  Attainability of the 25 model-only targets of sheet D run B.
E  Process-capability grid.
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import warnings, json, itertools
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import make_pipeline
from common import load, repeated_group_folds, FEATS, RES, DATA
from models import JointModel, energy_density_U

warnings.filterwarnings("ignore")
A, B1, B2, E, ext = load()
A["block"] = A.gid + "_b" + A.batch.astype(str); ext["block"] = ext.src + "_" + ext.gid
TOLS = [(0.2, 0.15), (0.3, 0.2), (0.5, 0.25)]
STRATS = ["PoS (proposed)", "PoS, no failure window", "PoS, no block variance", "Point match (same surrogate)",
          "Scaling-law recipe (closed form)", "Zero-coded forward network", "Inverse network", "Random pick", "Oracle"]


def recipe_fit(ok):
    """Two log-linear laws on conductive lines -> closed-form inverse at D = 0."""
    F = np.column_stack([np.ones(len(ok)), np.log(ok.P), np.log(ok.v), ok.D, ok.D ** 2])
    b = np.linalg.lstsq(F, np.column_stack([np.log(ok.R), np.log(ok.W)]), rcond=None)[0]     # (5, 2)
    return b


def recipe_solve(b, R_t, W_t, D=0.0):
    J = b[1:3, :].T                                    # d(lnR, lnW) / d(lnP, lnv)
    rhs = np.array([np.log(R_t), np.log(W_t)]) - b[0] - b[3] * D - b[4] * D ** 2
    lnP, lnv = np.linalg.solve(J, rhs)
    return np.array([lnP, lnv, D])


def cand_table(df):
    """One row per setting with its measured lines."""
    out = []
    for gid, d in df.groupby("gid"):
        c = d[d.Q == 1]
        out.append({"gid": gid, "P": d.P.iloc[0], "v": d.v.iloc[0], "D": d.D.iloc[0], "n": len(d), "n_ok": len(c), "yield": d.Q.mean(),
                    "R_gm": np.exp(np.log(c.R).mean()) if len(c) else np.nan, "W_gm": np.exp(np.log(c.W).mean()) if len(c) else np.nan,
                    "R_lines": d.R.values, "W_lines": d.W.values, "Q_lines": d.Q.values})
    return pd.DataFrame(out)


def realized(c, R_t, W_t, tr, tw):
    hit = (c["Q_lines"] == 1) & (np.abs(c["R_lines"] / R_t - 1) <= tr) & (np.abs(c["W_lines"] / W_t - 1) <= tw)
    return hit.mean()


def fold_job(rep, itr, ite):
    warnings.filterwarnings("ignore")
    tr = A.iloc[itr]; pool = pd.concat([cand_table(A.iloc[ite]), cand_table(ext)], ignore_index=True)
    Xp = pool[FEATS].values
    jm = JointModel().fit(tr); pr = jm.predict(Xp)
    # zero-coded multi-output forward network (encoding of the published data set)
    ysc = MinMaxScaler().fit(tr[["R", "W", "Q"]].values)
    fnet = make_pipeline(StandardScaler(), MLPRegressor((64, 64), alpha=1e-3, max_iter=4000, random_state=0)).fit(tr[FEATS].values, ysc.transform(tr[["R", "W", "Q"]].values))
    fz = ysc.inverse_transform(fnet.predict(Xp))
    # inverse network: properties -> parameters, conductive training lines (mean of 5 seeds)
    ok = tr[tr.Q == 1]
    Yin = np.column_stack([np.log(ok.R), np.log(ok.W)]); Xout = np.column_stack([np.log(ok.P), np.log(ok.v), ok.D])
    xs = StandardScaler().fit(Xout)
    inets = [make_pipeline(StandardScaler(), MLPRegressor((64, 64), alpha=1e-3, max_iter=4000, random_state=s)).fit(Yin, xs.transform(Xout)) for s in range(5)]
    Zp = xs.transform(np.column_stack([np.log(pool.P), np.log(pool.v), pool.D]))
    bsc = recipe_fit(ok)
    rows, pairs = [], []
    rng = np.random.default_rng(rep)
    targets = pool[pool.n_ok >= 3]
    for _, t in targets.iterrows():
        for (tr_, tw_) in TOLS:
            real = np.array([realized(c, t.R_gm, t.W_gm, tr_, tw_) for _, c in pool.iterrows()])
            pos = jm.spec_yield(Xp, t.R_gm, t.W_gm, tr_, tw_, pr=pr)
            pos_nw = jm.spec_yield(Xp, t.R_gm, t.W_gm, tr_, tw_, use_window=False, pr=pr)
            pos_nb = jm.spec_yield(Xp, t.R_gm, t.W_gm, tr_, tw_, use_block=False, pr=pr)
            dist = np.hypot((pr["lnR"] - np.log(t.R_gm)) / np.log1p(tr_), (pr["lnW"] - np.log(t.W_gm)) / np.log1p(tw_))
            dz = np.hypot((np.log(np.clip(fz[:, 0], 1e-3, None)) - np.log(t.R_gm)) / np.log1p(tr_), (np.log(np.clip(fz[:, 1], 1e-3, None)) - np.log(t.W_gm)) / np.log1p(tw_))
            xhat = np.mean([n.predict(np.array([[np.log(t.R_gm), np.log(t.W_gm)]])) for n in inets], axis=0)
            dinv = np.linalg.norm(Zp - xhat, axis=1)
            drec = np.linalg.norm(Zp - xs.transform(recipe_solve(bsc, t.R_gm, t.W_gm)[None, :]), axis=1)
            pick = {"PoS (proposed)": int(np.argmax(pos)), "PoS, no failure window": int(np.argmax(pos_nw)), "PoS, no block variance": int(np.argmax(pos_nb)),
                    "Point match (same surrogate)": int(np.argmin(dist)), "Zero-coded forward network": int(np.argmin(dz)),
                    "Inverse network": int(np.argmin(dinv)), "Scaling-law recipe (closed form)": int(np.argmin(drec)), "Oracle": int(np.argmax(real))}
            for s, i in pick.items():
                rows.append({"rep": rep, "target": t.gid, "tolR": tr_, "tolW": tw_, "strategy": s, "hit": real[i], "fail": 1 - pool["yield"].iloc[i],
                             "self": pool.gid.iloc[i] == t.gid, "target_yield": t["yield"], "pos_pred": pos[i]})
            rows.append({"rep": rep, "target": t.gid, "tolR": tr_, "tolW": tw_, "strategy": "Random pick", "hit": real.mean(), "fail": 1 - pool["yield"].mean(),
                         "self": 1 / len(pool), "target_yield": t["yield"], "pos_pred": pos.mean()})
            if (tr_, tw_) == TOLS[1]:
                pairs.append(pd.DataFrame({"rep": rep, "pos": pos, "pos_nw": pos_nw, "pos_nb": pos_nb, "real": real, "n": pool.n.values}))
    return pd.DataFrame(rows), pd.concat(pairs)


def run_AB():
    jobs = [(r, itr, ite) for r in range(5) for rr, k, itr, ite in repeated_group_folds(A.gid.values, 5, 1, seed=r)]
    res = Parallel(n_jobs=10)(delayed(fold_job)(*j) for j in jobs)
    R = pd.concat([a for a, b in res]); PR = pd.concat([b for a, b in res])
    R.to_csv(RES / "inverse_pool_benchmark_raw.csv", index=False)
    Rt = R.groupby(["tolR", "tolW", "strategy", "target"]).agg(hit=("hit", "mean"), fail=("fail", "mean"), self_pick=("self", "mean")).reset_index()
    summ = Rt.groupby(["tolR", "tolW", "strategy"]).agg(hit=("hit", "mean"), fail=("fail", "mean"), self_pick=("self_pick", "mean"), n=("hit", "size")).reset_index()
    # cluster bootstrap over targets for the paired difference PoS - point match / inverse network
    out = []
    for (tr_, tw_), d in R.groupby(["tolR", "tolW"]):
        piv = d.pivot_table(index="target", columns="strategy", values="hit", aggfunc="mean")
        rng = np.random.default_rng(0)
        for ref in ["Point match (same surrogate)", "Inverse network", "Zero-coded forward network", "Scaling-law recipe (closed form)", "PoS, no failure window", "PoS, no block variance"]:
            dd = (piv["PoS (proposed)"] - piv[ref]).values
            bs = [rng.choice(dd, len(dd)).mean() for _ in range(5000)]
            out.append({"tolR": tr_, "tolW": tw_, "reference": ref, "gain": dd.mean(), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "n_targets": len(dd)})
        # targets whose own setting is risky (yield < 1): where failure awareness can matter
        risky = d[d.target_yield < 1].pivot_table(index="target", columns="strategy", values="hit", aggfunc="mean")
        for s in STRATS:
            summ.loc[(summ.tolR == tr_) & (summ.tolW == tw_) & (summ.strategy == s), "hit_risky_targets"] = risky[s].mean()
            summ.loc[(summ.tolR == tr_) & (summ.tolW == tw_) & (summ.strategy == s), "fail_risky_targets"] = d[(d.target_yield < 1) & (d.strategy == s)].fail.mean()
    summ.to_csv(RES / "inverse_pool_benchmark.csv", index=False); pd.DataFrame(out).to_csv(RES / "inverse_pool_gain.csv", index=False)
    print(summ.round(3).to_string(index=False)); print(pd.DataFrame(out).round(3).to_string(index=False))
    # reliability of PoS over pairs
    rel = []
    for col, lab in [("pos", "PoS (proposed)"), ("pos_nw", "no failure window"), ("pos_nb", "no block variance")]:
        b = pd.cut(PR[col], [-1e-9, 0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
        t = PR.groupby(b, observed=True).agg(pred=(col, "mean"), real=("real", "mean"), n=("real", "size")).reset_index(drop=True); t["variant"] = lab
        t["brier"] = float(np.mean((PR[col] - PR.real) ** 2)); rel.append(t)
    rel = pd.concat(rel); rel.to_csv(RES / "pos_reliability.csv", index=False); print(rel.round(3).to_string(index=False))


def run_CDE():
    jm = JointModel().fit(A)
    # dense design grid inside the trained domain
    Pg = np.round(np.arange(4, 12.01, 0.2), 2); vg = np.round(np.arange(25, 250.1, 2.5), 1); Dg = np.round(np.arange(-0.5, 0.31, 0.1), 2)
    G = np.array(list(itertools.product(Pg, vg, Dg))); prG = jm.predict(G)
    print("grid", G.shape)
    # ---- C: authors' inverse targets
    rows = []
    T = pd.concat([B2.assign(set_id=B2.gid), E.assign(set_id="E_" + E.gid)])
    for sid, d in T.groupby("set_id", sort=False):
        Rt, Wt = d.R_set.iloc[0], d.W_set.iloc[0]; x_nn = d[FEATS].iloc[[0]].values
        c = {"Q_lines": d.Q.values, "R_lines": d.R.values, "W_lines": d.W.values}
        ok = d[d.Q == 1]
        row = {"set": sid, "src": d.src.iloc[0], "R_target": Rt, "W_target": Wt, "Q_target": d.Q_set.iloc[0], "P_nn": x_nn[0, 0], "v_nn": x_nn[0, 1], "D_nn": x_nn[0, 2],
               "U_nn": float(energy_density_U(x_nn)[0]), "n": len(d), "yield": d.Q.mean(), "R_meas": np.exp(np.log(ok.R).mean()) if len(ok) else np.nan,
               "W_meas": np.exp(np.log(ok.W).mean()) if len(ok) else np.nan}
        p1 = jm.predict(x_nn); row.update({"R_pred_at_nn": float(np.exp(p1["lnR"][0])), "W_pred_at_nn": float(np.exp(p1["lnW"][0])), "p_ok_at_nn": float(p1["p_ok"][0])})
        for (tr_, tw_) in TOLS:
            pos_g = jm.spec_yield(G, Rt, Wt, tr_, tw_, pr=prG); i = int(np.argmax(pos_g))
            row.update({f"hit_nn_{tr_}": realized(c, Rt, Wt, tr_, tw_), f"pos_nn_{tr_}": float(jm.spec_yield(x_nn, Rt, Wt, tr_, tw_)[0]), f"pos_best_{tr_}": float(pos_g[i])})
            if (tr_, tw_) == TOLS[1]:
                row.update({"P_best": G[i, 0], "v_best": G[i, 1], "D_best": G[i, 2], "R_pred_best": float(np.exp(prG["lnR"][i])), "W_pred_best": float(np.exp(prG["lnW"][i])),
                            "p_ok_best": float(prG["p_ok"][i])})
        rows.append(row)
    C = pd.DataFrame(rows)
    # re-ranking test: for each published target, choose among the 21 settings the authors actually printed
    pool = cand_table(ext); Xp = pool[FEATS].values; prp = jm.predict(Xp); bsc = recipe_fit(A[A.Q == 1])
    for (tr_, tw_) in TOLS:
        ours, orc, rec = [], [], []
        for _, r in C.iterrows():
            real = np.array([realized(c, r.R_target, r.W_target, tr_, tw_) for _, c in pool.iterrows()])
            pos = jm.spec_yield(Xp, r.R_target, r.W_target, tr_, tw_, pr=prp); ours.append(real[int(np.argmax(pos))]); orc.append(real.max())
            xr = recipe_solve(bsc, r.R_target, r.W_target); dz = np.hypot(np.log(pool.P) - xr[0], np.log(pool.v) - xr[1]) + np.abs(pool.D - xr[2])
            rec.append(real[int(np.argmin(dz.values))])
        C[f"hit_rerank_pos_{tr_}"] = ours; C[f"hit_rerank_oracle_{tr_}"] = orc; C[f"hit_rerank_recipe_{tr_}"] = rec
    xr = np.array([recipe_solve(bsc, r.R_target, r.W_target) for _, r in C.iterrows()]); C["P_recipe"] = np.exp(xr[:, 0]); C["v_recipe"] = np.exp(xr[:, 1])
    C.to_csv(RES / "authors_inverse_targets.csv", index=False)
    for (tr_, tw_) in TOLS:
        d = (C[f"hit_rerank_pos_{tr_}"] - C[f"hit_nn_{tr_}"]).values; rng = np.random.default_rng(0); bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
        print(f"re-ranking, tol {tr_}/{tw_}: published-network setting hit={C[f'hit_nn_{tr_}'].mean():.3f} | PoS pick among the 21 printed settings hit={C[f'hit_rerank_pos_{tr_}'].mean():.3f} "
              f"| recipe pick={C[f'hit_rerank_recipe_{tr_}'].mean():.3f} | oracle={C[f'hit_rerank_oracle_{tr_}'].mean():.3f} | paired gain {d.mean():.3f} [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]")
    pd.set_option("display.width", 280); pd.set_option("display.max_columns", 50)
    print(C.round(2).to_string(index=False))
    for (tr_, tw_) in TOLS:
        print(f"tol {tr_}/{tw_}: realised hit at NN settings mean={C[f'hit_nn_{tr_}'].mean():.3f}; predicted PoS at NN settings mean={C[f'pos_nn_{tr_}'].mean():.3f}; "
              f"predicted PoS at proposed settings mean={C[f'pos_best_{tr_}'].mean():.3f}; corr(pred,real)={np.corrcoef(C[f'pos_nn_{tr_}'], C[f'hit_nn_{tr_}'])[0,1]:.2f}")
    # ---- D: twofold-control run B targets (model-only in the source data)
    D2 = pd.read_csv(DATA / "D_runB.csv"); rows = []
    for _, t in D2.iterrows():
        pos_g = jm.spec_yield(G, t.R_set, t.W_set, 0.3, 0.2, pr=prG); i = int(np.argmax(pos_g))
        acc = lambda a, b: min(a, b) / max(a, b) if max(a, b) > 0 else 1.0
        x_nn = np.array([[t.P_nn, t.v_nn, t.D_nn]]); p1 = jm.predict(x_nn)
        rows.append({"idx": t.idx, "R_set": t.R_set, "W_set": t.W_set, "max_PoS": float(pos_g[i]), "P_best": G[i, 0], "v_best": G[i, 1], "D_best": G[i, 2],
                     "R_at_best": float(np.exp(prG["lnR"][i])), "W_at_best": float(np.exp(prG["lnW"][i])),
                     "nn_cycle_acc_R": acc(t.R_set, t.R_nn), "nn_cycle_acc_W": acc(t.W_set, t.W_nn), "nn_Q_back": t.Q_nn,
                     "PoS_at_nn": float(jm.spec_yield(x_nn, t.R_set, t.W_set, 0.3, 0.2)[0]), "p_ok_at_nn": float(p1["p_ok"][0]),
                     "R_ours_at_nn": float(np.exp(p1["lnR"][0])), "W_ours_at_nn": float(np.exp(p1["lnW"][0]))})
    Dd = pd.DataFrame(rows); Dd["nn_cycle_J"] = (Dd.nn_cycle_acc_R * Dd.nn_cycle_acc_W) ** 0.5; Dd.to_csv(RES / "sheetD_attainability.csv", index=False)
    print(Dd.round(2).to_string(index=False))
    print("sheet D run B: targets with max PoS < 0.05:", int((Dd.max_PoS < 0.05).sum()), "of", len(Dd), "; Spearman(max PoS, NN cycle J) =",
          round(Dd[["max_PoS", "nn_cycle_J"]].corr(method="spearman").iloc[0, 1], 2))
    # ---- E: capability grid (D = 0) and attainable set
    g0 = G[np.isclose(G[:, 2], 0.0)]; pr0 = jm.predict(g0); mr, mw, sr, sw, rho, pok = jm.moments(g0, pr=pr0)
    cap = pd.DataFrame({"P": g0[:, 0], "v": g0[:, 1], "p_ok": pok, "R": np.exp(mr), "W": np.exp(mw), "sd_lnR": sr, "sd_lnW": sw,
                        "tol90_R_factor": np.exp(1.645 * sr), "tol90_W_factor": np.exp(1.645 * sw)})
    cap.to_csv(RES / "capability_grid_D0.csv", index=False)
    allg = pd.DataFrame({"P": G[:, 0], "v": G[:, 1], "D": G[:, 2], "p_ok": prG["p_ok"], "R": np.exp(prG["lnR"]), "W": np.exp(prG["lnW"])})
    allg.to_csv(RES / "design_grid_predictions.csv", index=False)
    w = cap[cap.p_ok > 0.9]
    print(f"inside the >90% window (D=0): median 90% tolerance factor R x{w.tol90_R_factor.median():.2f}, W x{w.tol90_W_factor.median():.2f}; "
          f"lowest predicted R with p_ok>0.9: {w.R.min():.1f} Ohm/mm; lowest R with p_ok>0.5: {cap[cap.p_ok>0.5].R.min():.1f}")
    json.dump({"rho_block": jm.rho_block_, "rho_line": jm.rho_line_, "tau_R": np.sqrt(jm.mR_.tau2_), "sigma_R": np.sqrt(jm.mR_.sigma2_),
               "tau_W": np.sqrt(jm.mW_.tau2_), "sigma_W": np.sqrt(jm.mW_.sigma2_), "window": jm.win_.exponents(),
               "U_thresholds_50pct": {"ignition": float(np.exp(jm.win_.mu_[0] - jm.win_.theta_[0] / jm.win_.theta_[1] * jm.win_.sd_[0])),
                                      "ablation": float(np.exp(jm.win_.mu_[0] - jm.win_.theta_[2] / jm.win_.theta_[3] * jm.win_.sd_[0]))}},
              open(RES / "joint_model_summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    import sys
    if "--skip-pool" not in sys.argv:
        run_AB()
    run_CDE()
