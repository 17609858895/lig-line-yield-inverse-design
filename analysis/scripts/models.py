"""Proposed failure-aware, replicate-aware surrogate.

WindowModel   P(conductive | x) = (1 - eps) * sigma(z_ign(x)) * sigma(-z_abl(x))
              two boundaries, each linear in (ln P, ln v, D, D^2), plus a background
              defect rate eps.  Fitted by penalised maximum likelihood on binary Q.
HierGP        ln y = power law + GP residual, trained on block means with known
              line-noise/n_i on the diagonal and a learned block-to-block variance.
JointModel    window x bivariate log-normal (R, W) -> probability that a new line
              (new print block) is conductive and inside a tolerance box.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import multivariate_normal, norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.linear_model import LinearRegression


def phys(X):
    X = np.asarray(X, float)
    return np.column_stack([np.log(X[:, 0]), np.log(X[:, 1]), X[:, 2], X[:, 2] ** 2])


def phys_pos(X):
    """Free exponents plus the position of the line inside its 5-line block (column 3)."""
    X = np.asarray(X, float)
    return np.column_stack([phys(X[:, :3]), X[:, 3]])


def feat_led(X):
    """Single dose axis: linear energy density P/v, with defocus terms."""
    X = np.asarray(X, float)
    return np.column_stack([np.log(X[:, 0] / X[:, 1]), X[:, 2], X[:, 2] ** 2])


D_FOCUS_MM = 0.05


def energy_density_U(X):
    """Volumetric energy density of the source article, J/mm^3:
    U = P / (v * A_F * dA_F), A_F = pi/4 d_F^2, dA_F = pi/4 (1 + 0.1|D|)^2."""
    X = np.asarray(X, float)
    a_f = np.pi / 4 * D_FOCUS_MM ** 2
    da = np.pi / 4 * (1 + 0.1 * np.abs(X[:, 2])) ** 2
    return X[:, 0] / (X[:, 1] * a_f * da)


def feat_U(X):
    return np.log(energy_density_U(X))[:, None]


FEATS_FN = {"free": phys, "free+pos": phys_pos, "LED": feat_led, "U": feat_U}
FEAT_NAMES = {"free": ["lnP", "lnv", "D", "D2"], "free+pos": ["lnP", "lnv", "D", "D2", "pos"], "LED": ["lnLED", "D", "D2"], "U": ["lnU"]}


class WindowModel:
    def __init__(self, l2=0.05, defect_floor=False, two_sided=True, n_starts=6, seed=0, feat="free", init=None):
        self.l2, self.defect_floor, self.two_sided, self.n_starts, self.seed = l2, defect_floor, two_sided, n_starts, seed
        self.feat, self.init = feat, init

    def _unpack(self, th):
        k = self.k
        tu = th[:k + 1]
        to = th[k + 1:2 * k + 2] if self.two_sided else None
        eps = expit(th[-1]) if self.defect_floor else 0.0
        return tu, to, eps

    def _p(self, th, F):
        tu, to, eps = self._unpack(th)
        p = expit(tu[0] + F @ tu[1:])
        if self.two_sided:
            p = p * expit(-(to[0] + F @ to[1:]))
        return np.clip((1 - eps) * p, 1e-9, 1 - 1e-9)

    def _nll(self, th, F, y):
        p = self._p(th, F)
        tu, to, _ = self._unpack(th)
        pen = np.sum(tu[1:] ** 2) + (np.sum(to[1:] ** 2) if self.two_sided else 0.0)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + self.l2 * pen / len(y) * 10

    def fit(self, X, y):
        self.fn_ = FEATS_FN[self.feat]
        F = self.fn_(X); self.mu_, self.sd_ = F.mean(0), F.std(0) + 1e-12
        F = (F - self.mu_) / self.sd_; self.k = F.shape[1]
        n_par = (self.k + 1) * (2 if self.two_sided else 1) + (1 if self.defect_floor else 0)
        rng = np.random.default_rng(self.seed); best = None
        for s in range(self.n_starts):
            if self.init is not None and len(self.init) == n_par:
                th0 = np.array(self.init, float) + rng.normal(0, 0.2 * (s > 0), n_par)
            else:
                th0 = rng.normal(0, 0.5, n_par)
                # start: both boundaries move with dose (first feature is ln P or the dose itself)
                th0[0] = 3.0; th0[1] = 2.0
                if self.k >= 4:
                    th0[2] = -1.0
                if self.two_sided:
                    th0[self.k + 1] = -3.0; th0[self.k + 2] = 1.5
                    if self.k >= 4:
                        th0[self.k + 3] = -2.5
                if self.defect_floor:
                    th0[-1] = -3.0
                th0 = th0 + rng.normal(0, 0.3 * (s > 0), n_par)
            r = minimize(self._nll, th0, args=(F, np.asarray(y, float)), method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        self.theta_ = best.x
        return self

    def predict_proba(self, X):
        F = (self.fn_(X) - self.mu_) / self.sd_
        return self._p(self.theta_, F)

    def parts(self, X):
        """Return ignition probability, ablation probability and defect rate."""
        F = (self.fn_(X) - self.mu_) / self.sd_
        tu, to, eps = self._unpack(self.theta_)
        p_ign = expit(tu[0] + F @ tu[1:])
        p_abl = expit(to[0] + F @ to[1:]) if self.two_sided else np.zeros(len(F))
        return p_ign, p_abl, eps

    def exponents(self):
        """Boundary coefficients on the natural (unstandardised) ln P, ln v, D, D^2 scale."""
        tu, to, eps = self._unpack(self.theta_)
        nm = FEAT_NAMES[self.feat]
        out = {"ign": dict(zip(nm, tu[1:] / self.sd_)), "eps": float(eps)}
        if self.two_sided:
            out["abl"] = dict(zip(nm, to[1:] / self.sd_))
        return out


class HierGP:
    """Gray-box regressor on block means with a hierarchical noise model."""
    def __init__(self, backbone=True, residual=True, block_noise=True, seed=0):
        self.backbone, self.residual, self.block_noise, self.seed = backbone, residual, block_noise, seed

    def fit(self, X, y, block):
        d = pd.DataFrame(np.asarray(X, float), columns=["P", "v", "D"]); d["y"] = np.asarray(y, float); d["b"] = np.asarray(block)
        g = d.groupby("b"); bm = g.agg(P=("P", "first"), v=("v", "first"), D=("D", "first"), y=("y", "mean"), n=("y", "size"))
        var_w = g.y.var().dropna(); n_w = g.y.size()[var_w.index]
        self.sigma2_ = float(np.sum((n_w - 1) * var_w) / max(np.sum(n_w - 1), 1))   # line-to-line variance
        Xb, yb, nb = bm[["P", "v", "D"]].values, bm.y.values, bm.n.values
        F = phys(Xb)
        if self.backbone:
            self.lin_ = LinearRegression().fit(F, yb, sample_weight=nb); mu = self.lin_.predict(F)
        else:
            self.lin_ = None; self.y0_ = float(np.average(yb, weights=nb)); mu = np.full(len(yb), self.y0_)
        r = yb - mu
        self.Fmu_, self.Fsd_ = F[:, :3].mean(0), F[:, :3].std(0) + 1e-12
        Z = (F[:, :3] - self.Fmu_) / self.Fsd_
        if self.residual:
            k = C(0.05, (1e-4, 1e1)) * RBF([1.0, 1.0, 1.0], (3e-1, 3e1))
            if self.block_noise:
                k = k + WhiteKernel(0.02, (1e-5, 1e0)); alpha = self.sigma2_ / nb
            else:
                alpha = np.full(len(nb), 1e-6) + self.sigma2_ / nb
            self.gp_ = GaussianProcessRegressor(k, alpha=alpha, normalize_y=False, n_restarts_optimizer=3, random_state=self.seed).fit(Z, r)
            self.tau2_ = float(self.gp_.kernel_.k2.noise_level) if self.block_noise else 0.0
        else:
            self.gp_ = None
            # method-of-moments block variance from backbone residuals
            self.tau2_ = float(max(np.average(r ** 2, weights=nb) - np.mean(self.sigma2_ / nb), 0.0)) if self.block_noise else 0.0
        return self

    def predict(self, X, return_var=False):
        F = phys(X); mu = self.lin_.predict(F) if self.lin_ is not None else np.full(len(F), self.y0_)
        epi = np.zeros(len(F))
        if self.gp_ is not None:
            Z = (F[:, :3] - self.Fmu_) / self.Fsd_
            m, s = self.gp_.predict(Z, return_std=True); mu = mu + m
            epi = np.maximum(s ** 2 - self.tau2_, 0.0)      # sklearn adds the white-noise level to the predictive variance
        if not return_var:
            return mu
        return mu, {"epistemic": epi, "block": np.full(len(F), self.tau2_), "line": np.full(len(F), self.sigma2_)}


class JointModel:
    def __init__(self, window_kw=None, gp_kw=None):
        self.window_kw, self.gp_kw = window_kw or {"feat": "U"}, gp_kw or {}

    def fit(self, df):
        """df needs P, v, D, R, W, Q and a 'block' column (print block id)."""
        X = df[["P", "v", "D"]].values
        self.win_ = WindowModel(**self.window_kw).fit(X, df.Q.values)
        ok = df[df.Q == 1]
        self.mR_ = HierGP(**self.gp_kw).fit(ok[["P", "v", "D"]].values, np.log(ok.R.values), ok.block.values)
        self.mW_ = HierGP(**self.gp_kw).fit(ok[["P", "v", "D"]].values, np.log(ok.W.values), ok.block.values)
        # residual correlations at block and line level
        pr, pw = self.mR_.predict(ok[["P", "v", "D"]].values), self.mW_.predict(ok[["P", "v", "D"]].values)
        e = pd.DataFrame({"b": ok.block.values, "r": np.log(ok.R.values) - pr, "w": np.log(ok.W.values) - pw})
        bm = e.groupby("b")[["r", "w"]].mean(); wi = e[["r", "w"]] - e.groupby("b")[["r", "w"]].transform("mean")
        self.rho_block_ = float(np.corrcoef(bm.r, bm.w)[0, 1]); self.rho_line_ = float(np.corrcoef(wi.r, wi.w)[0, 1])
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if len(X) > 5000:      # chunk large design grids to keep kernel matrices small
            parts = [self.predict(X[i:i + 5000]) for i in range(0, len(X), 5000)]
            cat = lambda f: np.concatenate([f(q) for q in parts])
            return {"p_ok": cat(lambda q: q["p_ok"]), "lnR": cat(lambda q: q["lnR"]), "lnW": cat(lambda q: q["lnW"]),
                    "vR": {k: cat(lambda q: q["vR"][k]) for k in ("epistemic", "block", "line")},
                    "vW": {k: cat(lambda q: q["vW"][k]) for k in ("epistemic", "block", "line")}}
        p = self.win_.predict_proba(X)
        mr, vr = self.mR_.predict(X, True); mw, vw = self.mW_.predict(X, True)
        return {"p_ok": p, "lnR": mr, "lnW": mw, "vR": vr, "vW": vw}

    def cov_line(self, pr, i, level="line"):
        """2x2 covariance of (ln R, ln W) for one new line in a new block (or the block mean)."""
        vr, vw = pr["vR"], pr["vW"]
        sr = vr["epistemic"][i] + vr["block"][i]; sw = vw["epistemic"][i] + vw["block"][i]
        c = self.rho_block_ * np.sqrt(vr["block"][i] * vw["block"][i])
        if level == "line":
            c += self.rho_line_ * np.sqrt(vr["line"][i] * vw["line"][i]); sr += vr["line"][i]; sw += vw["line"][i]
        return np.array([[sr, c], [c, sw]])

    def moments(self, X, level="line", use_block=True, pr=None):
        """Predictive mean, SD and correlation of (ln R, ln W) for a new line in a new block."""
        pr = self.predict(X) if pr is None else pr
        vr, vw = pr["vR"], pr["vW"]
        br, bw = (vr["block"], vw["block"]) if use_block else (0 * vr["block"], 0 * vw["block"])
        sr2, sw2 = vr["epistemic"] + br, vw["epistemic"] + bw
        c = self.rho_block_ * np.sqrt(br * bw)
        if level == "line":
            sr2 = sr2 + vr["line"]; sw2 = sw2 + vw["line"]; c = c + self.rho_line_ * np.sqrt(vr["line"] * vw["line"])
        sr, sw = np.sqrt(sr2), np.sqrt(sw2)
        return pr["lnR"], pr["lnW"], sr, sw, np.clip(c / (sr * sw), -0.95, 0.95), pr["p_ok"]

    def spec_yield(self, X, R_t, W_t, tol_R=0.2, tol_W=0.15, use_window=True, level="line", use_block=True, pr=None):
        """P(conductive and |R/R_t - 1| <= tol_R and |W/W_t - 1| <= tol_W) for each row of X.
        Bivariate-normal box probability by Gauss-Legendre integration over the ln R margin."""
        mr, mw, sr, sw, rho, p_ok = self.moments(X, level, use_block, pr)
        a1, b1 = (np.log(R_t * (1 - tol_R)) - mr) / sr, (np.log(R_t * (1 + tol_R)) - mr) / sr
        a2, b2 = (np.log(W_t * (1 - tol_W)) - mw) / sw, (np.log(W_t * (1 + tol_W)) - mw) / sw
        t, w = np.polynomial.legendre.leggauss(32)
        z = 0.5 * (b1 - a1)[:, None] * t[None, :] + 0.5 * (b1 + a1)[:, None]
        k = np.sqrt(1 - rho ** 2)[:, None]
        inner = norm.cdf((b2[:, None] - rho[:, None] * z) / k) - norm.cdf((a2[:, None] - rho[:, None] * z) / k)
        box = 0.5 * (b1 - a1) * np.sum(w[None, :] * norm.pdf(z) * inner, axis=1)
        return np.clip(box, 0, 1) * (p_ok if use_window else 1.0)
