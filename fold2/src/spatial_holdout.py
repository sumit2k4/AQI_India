"""Spatial holdout test of the boosted models.

Two designs, each trained on the training years of a subset of stations WITHOUT the station-identity
feature and evaluated on the test year of the held-out stations:

  stations : one fifth of the stations of every city with at least three stations is held out (seeded), so
             every held-out station has training-set neighbours in its own city;
  cities   : three whole cities are held out (one Indo-Gangetic, one intermediate, one southern), so the
             held-out stations have no training-set neighbour in their city.

Models: univariate GBM, unweighted fusion GBM, weighting-only GBM and the gated severity-weighted experts (RGF
point forecast), all with the hyperparameters of the main experiments; persistence as the reference.  For every
held-out station the same metrics are also computed for the main-experiment predictions (same-station setting)
so that the transfer penalty can be read directly.

Output: results/spatial_holdout.csv

    python src/spatial_holdout.py [--horizons 6,24] [--train-end 2023-12-31] [--test-year 2025] [--quick]
"""
import argparse
import gc
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval as T  # noqa: E402
from rgdf import memberships, REGIMES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
SEED = 42
HOLDOUT_CITIES = ["Noida", "Lucknow", "Hyderabad"]
TRAIN_START = "2019-01-08"


def exceed(y, p, thr=250.0):
    ev, wa = y > thr, p > thr
    tp = int((ev & wa).sum()); fp = int((~ev & wa).sum()); fn = int((ev & ~wa).sum())
    return dict(pod=tp / max(tp + fn, 1), far=fp / max(tp + fp, 1), csi=tp / max(tp + fp + fn, 1), n_events=int(ev.sum()))


def metrics(d, col, h):
    m = d[col].notna() & d.y.notna()
    y, p = d.y.values[m], d[col].values[m].astype("float64")
    sev = y > 250
    esc = (d.pm25_lag0.values[m] <= 250) & sev
    out = dict(mae=float(np.abs(p - y).mean()), n=int(m.sum()),
               mae_severe=float(np.abs(p - y)[sev].mean()) if sev.any() else np.nan, n_severe=int(sev.sum()),
               mae_escalation=float(np.abs(p - y)[esc].mean()) if esc.any() else np.nan, n_escalation=int(esc.sum()))
    out.update(exceed(y, p))
    return out


def choose_stations(meta, rng):
    held = []
    for city, g in meta.groupby("city"):
        sids = sorted(g.sid)
        if len(sids) >= 3:
            k = max(1, int(round(len(sids) / 5.0)))
            held += list(rng.choice(sids, size=k, replace=False))
    return sorted(held)


def fit(X, y, w, params, cat):
    m = lgb.LGBMRegressor(**params)
    m.fit(X, y, sample_weight=w, categorical_feature=cat)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="6,24")
    ap.add_argument("--train-end", default="2023-12-31")
    ap.add_argument("--test-year", default="2025")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    horizons = [int(x) for x in a.horizons.split(",")]
    params = dict(T.LGB_PARAMS)
    if a.quick:
        params["n_estimators"] = 20

    df = pd.read_parquet(os.path.join(PROC, "hourly_pm25.parquet"))
    T.meta_sid = df[["sid", "city"]].drop_duplicates()
    meta = T.meta_sid
    rng = np.random.default_rng(SEED)
    designs = {"stations": choose_stations(meta, rng),
               "cities": sorted(meta[meta.city.isin(HOLDOUT_CITIES)].sid)}
    for k, v in designs.items():
        print("design", k, ":", len(v), "held-out stations", flush=True)
    panels, full_idx = T.build_base(df)
    del df
    gc.collect()

    rows = []
    for h in horizons:
        print("=== horizon", h, "===", flush=True)
        data = T.make_features(panels, full_idx, h)
        feat_all = [c for c in data.columns if c not in ("y", "ts", "sid", "city", "sid_code")]   # no station identity
        feat_uni = [c for c in feat_all if c.startswith("pm25_")] + ["hour_sin", "hour_cos", "mon_sin", "mon_cos", "dow"]
        tr_all = data[(data.ts >= TRAIN_START) & (data.ts <= pd.Timestamp(a.train_end + " 23:00") - pd.Timedelta(hours=h))]
        te_all = data[(data.ts >= a.test_year + "-01-01") & (data.ts <= a.test_year + "-12-31 23:00")]
        del data
        gc.collect()
        main_preds = pd.read_parquet(os.path.join(RES, "preds_h%d.parquet" % h))
        main_preds = main_preds[main_preds.ts >= a.test_year + "-01-01"]
        if a.quick:
            tr_all = tr_all.sample(frac=0.05, random_state=SEED)

        for design, held in designs.items():
            t0 = time.time()
            tr = tr_all[~tr_all.sid.isin(held)]
            te = te_all[te_all.sid.isin(held)].copy()
            print(design, "train rows", len(tr), "test rows", len(te), flush=True)
            sev_w = np.minimum(1.0 + (tr.y.values / 250.0) ** 2, 20.0)
            # univariate GBM
            m = fit(tr[feat_uni], tr.y, None, params, [])
            te["ho_lgbm_uni"] = m.predict(te[feat_uni]).astype("float32")
            # unweighted fusion GBM
            m = fit(tr[feat_all], tr.y, None, params, [])
            te["ho_stpf"] = m.predict(te[feat_all]).astype("float32")
            # weighting only
            m = fit(tr[feat_all], tr.y, sev_w, params, [])
            te["ho_stpf_w"] = m.predict(te[feat_all]).astype("float32")
            # gated severity-weighted experts (RGF point forecast)
            wl, wm, wh = memberships(tr.pm25_lag0)
            Wtr = dict(low=wl, mid=wm, high=wh)
            tl, tm, th = memberships(te.pm25_lag0)
            Wte = dict(low=tl, mid=tm, high=th)
            acc = np.zeros(len(te), dtype="float64")
            for r in REGIMES:
                msk = Wtr[r] > 0
                m = fit(tr.loc[msk, feat_all], tr.loc[msk, "y"], (Wtr[r] * sev_w)[msk], params, [])
                acc += Wte[r] * m.predict(te[feat_all])
            te["ho_rgdf_nodecomp"] = acc.astype("float32")
            te["ho_persistence"] = te.pm25_lag0.values
            # same-station reference from the main experiment
            ref = main_preds[main_preds.sid.isin(held)][["ts", "sid", "persistence", "lgbm_uni", "stpf", "stpf_w", "rgdf_nodecomp"]]
            te = te.merge(ref, on=["ts", "sid"], how="left")
            for model in ("persistence", "lgbm_uni", "stpf", "stpf_w", "rgdf_nodecomp"):
                for setting, col in (("holdout", "ho_" + model), ("same_station", model)):
                    if col not in te.columns:
                        continue
                    r = metrics(te, col, h)
                    r.update(design=design, h=h, model=model, setting=setting, n_stations=len(held))
                    rows.append(r)
            print(design, "done in %.0f s" % (time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(RES, "spatial_holdout.csv"), index=False)
        del tr_all, te_all, main_preds
        gc.collect()
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "spatial_holdout.csv"), index=False)
    pd.DataFrame([dict(design=k, sid=s, city=meta.set_index("sid").city[s]) for k, v in designs.items() for s in v]) \
        .to_csv(os.path.join(RES, "spatial_holdout_stations.csv"), index=False)
    print(out.pivot_table(index=["design", "model"], columns=["h", "setting"], values="mae_severe").round(1))
    print("SPATIAL HOLDOUT DONE", flush=True)


if __name__ == "__main__":
    main()
