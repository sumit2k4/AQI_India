"""Feature attribution of the RGF experts with TreeSHAP and partial dependence.

Uses the boosters saved by rgdf.py (results/models/rgdf_nodecomp_<regime>_h<h>.txt)
for the proposed configuration (gated severity-weighted experts on y). For a
stratified sample of test hours the exact SHAP values of each expert are read
from LightGBM (pred_contrib=True) and combined with the fuzzy memberships, which
gives the attribution of the gated forecast because the forecast is a
membership-weighted sum of the experts:

    phi_gated(x) = sum_r w_r(x) * phi_r(x).

Outputs (results/):
  shap_summary_h<h>.csv     mean |SHAP| and mean SHAP per feature, overall, by
                            issue-time regime, by target regime and on the
                            escalation subset, plus the per-expert values
  shap_sample_h<h>.parquet  the sampled rows with their SHAP values (for figures)
  pdp_h<h>.csv              partial-dependence curves of the gated forecast for
                            the TOP_PD features, overall and per issue-time regime

    python src/shap_experts.py --h 24
"""
import argparse
import gc
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval as T  # noqa: E402
from rgdf import REGIMES, memberships  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MOD = os.path.join(RES, "models")
BINS = [-np.inf, 60, 120, 250, np.inf]
BIN_NAMES = ["<=60", "60-120", "120-250", ">250"]
PER_BIN = 25_000     # sampled test hours per issue-time regime bin
TOP_PD = 10          # features with partial-dependence curves
PD_GRID = 25
SEED = 42


def gated_predict(models, X, feat):
    wl, wm, wh = memberships(X.pm25_lag0.values)
    W = dict(low=wl, mid=wm, high=wh)
    out = np.zeros(len(X))
    for r in REGIMES:
        out += W[r] * models[r].predict(X[feat])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=24)
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--pdp-extra", default="ws,at,rh",
                    help="comma-separated features added to the partial-dependence set")
    ap.add_argument("--pdp-only", action="store_true",
                    help="skip the SHAP pass and recompute only the partial-dependence curves")
    a = ap.parse_args()
    h = a.h
    models = {r: lgb.Booster(model_file=os.path.join(MOD, "rgdf_nodecomp_%s_h%d.txt" % (r, h)))
              for r in REGIMES}

    df = pd.read_parquet(os.path.join(T.PROC, "hourly_pm25.parquet"))
    T.meta_sid = df[["sid", "city"]].drop_duplicates()
    panels, full_idx = T.build_base(df)
    data = T.make_features(panels, full_idx, h)
    te = data[data.ts >= a.test_start].copy()
    del data, panels, df
    gc.collect()
    feat = [c for c in te.columns if c not in ("y", "ts", "sid", "city")]
    assert feat == models["low"].feature_name(), "feature order differs from the saved model"

    te["issue_regime"] = pd.cut(te.pm25_lag0, BINS, labels=BIN_NAMES)
    te["target_regime"] = pd.cut(te.y, BINS, labels=BIN_NAMES)
    te["escalation"] = (te.pm25_lag0 <= 250) & (te.y > 250)
    rng = np.random.default_rng(SEED)
    parts = []
    for b in BIN_NAMES:
        g = te[te.issue_regime == b]
        parts.append(g.sample(min(PER_BIN, len(g)), random_state=SEED))
    esc = te[te.escalation]
    parts.append(esc.sample(min(PER_BIN, len(esc)), random_state=SEED))
    S = pd.concat(parts).drop_duplicates(subset=["ts", "sid"]).reset_index(drop=True)
    print("sample rows:", len(S), "escalation rows:", int(S.escalation.sum()), flush=True)

    if a.pdp_only:
        summ = pd.read_csv(os.path.join(RES, "shap_summary_h%d.csv" % h))
        top = (summ[(summ.scope == "overall")].sort_values("mean_abs_shap", ascending=False)
               .feature.head(TOP_PD).tolist())
    else:
        wl, wm, wh = memberships(S.pm25_lag0.values)
        W = dict(low=wl, mid=wm, high=wh)
        X = S[feat]
        phi = {}
        gated = np.zeros((len(S), len(feat) + 1))
        for r in REGIMES:
            c = models[r].predict(X, pred_contrib=True)      # (n, nfeat + 1), last = bias
            phi[r] = c
            gated += W[r][:, None] * c
        cols = feat + ["bias"]
        out = S[["ts", "sid", "city", "y", "pm25_lag0", "issue_regime", "target_regime", "escalation"]].copy()
        for j, c in enumerate(cols):
            out["shap_" + c] = gated[:, j].astype("float32")
        out["w_low"], out["w_mid"], out["w_high"] = wl, wm, wh
        out["pred"] = gated.sum(axis=1).astype("float32")
        out.to_parquet(os.path.join(RES, "shap_sample_h%d.parquet" % h), index=False)

        rows = []

        def summarise(mask, scope, group, mat):
            m = mask.values if hasattr(mask, "values") else mask
            if m.sum() == 0:
                return
            for j, c in enumerate(cols[:-1]):
                rows.append(dict(scope=scope, group=group, feature=c, n=int(m.sum()),
                                 mean_abs_shap=float(np.abs(mat[m, j]).mean()),
                                 mean_shap=float(mat[m, j].mean())))

        allm = pd.Series(True, index=S.index)
        summarise(allm, "overall", "all", gated)
        for b in BIN_NAMES:
            summarise(S.issue_regime == b, "issue_regime", b, gated)
            summarise(S.target_regime == b, "target_regime", b, gated)
        summarise(S.escalation, "transition", "escalation", gated)
        for r in REGIMES:
            summarise(allm, "expert", r, phi[r])
        summ = pd.DataFrame(rows)
        summ.to_csv(os.path.join(RES, "shap_summary_h%d.csv" % h), index=False)
        top = (summ[(summ.scope == "overall")].sort_values("mean_abs_shap", ascending=False)
               .feature.head(TOP_PD).tolist())
        print("top features (mean |SHAP|, overall):")
        print(summ[(summ.scope == "overall")].sort_values("mean_abs_shap", ascending=False)
              .head(15)[["feature", "mean_abs_shap", "mean_shap"]].round(3).to_string())

    # partial dependence of the gated forecast on the leading features
    pd_rows = []
    base = S.sample(min(5000, len(S)), random_state=SEED)
    extra = [f for f in a.pdp_extra.split(",") if f and f in te.columns and f not in top]
    for f in top + extra:
        if f in ("sid_code", "dow"):
            continue
        grid = np.quantile(te[f].dropna(), np.linspace(0.02, 0.98, PD_GRID))
        for scope, sub in [("all", base)] + [(b, base[base.issue_regime == b]) for b in BIN_NAMES]:
            if len(sub) < 200:
                continue
            for v in grid:
                Xg = sub.copy()
                Xg[f] = v
                if f == "pm25_lag0":
                    pred = gated_predict(models, Xg, feat)
                else:
                    pred = gated_predict(models, Xg, feat)
                pd_rows.append(dict(feature=f, regime=scope, value=float(v), pd=float(pred.mean()), n=len(sub)))
        print("pdp", f, flush=True)
    pd.DataFrame(pd_rows).to_csv(os.path.join(RES, "pdp_h%d.csv" % h), index=False)
    print("SHAP DONE h=%d" % h, flush=True)


if __name__ == "__main__":
    main()
