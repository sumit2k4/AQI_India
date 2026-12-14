"""Ordinary least squares on the full feature vector (unregularised linear
reference next to the Ridge baseline). Same features, median imputation and
splits as the Ridge model of train_eval.py. Appends the column `ols` to
results/preds_h{h}.parquet and writes results/cost_ols.csv (fit time, number of
features, condition number of the standardised design matrix).

    python src/ols_baseline.py                      # primary fold dates
    python src/ols_baseline.py --train-end 2022-12-31 --cal-start 2023-01-01 \
        --cal-end 2023-12-31 --test-start 2024-01-01   # rolling-origin fold
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-start", default="2019-01-08")
    ap.add_argument("--train-end", default="2023-12-31")
    ap.add_argument("--cal-start", default="2024-01-01")
    ap.add_argument("--cal-end", default="2024-12-31")
    ap.add_argument("--test-start", default="2025-01-01")
    a = ap.parse_args()

    df = pd.read_parquet(os.path.join(T.PROC, "hourly_pm25.parquet"))
    T.meta_sid = df[["sid", "city"]].drop_duplicates()
    panels, full_idx = T.build_base(df)
    cost = []
    for h in T.HORIZONS:
        f = os.path.join(T.RES, "preds_h%d.parquet" % h)
        data = T.make_features(panels, full_idx, h)
        tr = data[(data.ts >= a.train_start)
                  & (data.ts <= pd.Timestamp(a.train_end + " 23:00") - pd.Timedelta(hours=h))]
        ca = data[(data.ts >= a.cal_start)
                  & (data.ts <= pd.Timestamp(a.cal_end + " 23:00") - pd.Timedelta(hours=h))]
        te = data[data.ts >= a.test_start]
        feat = [c for c in data.columns if c not in ("y", "ts", "sid", "city")]
        del data
        gc.collect()
        Xtr = tr[feat]
        med = Xtr.median(numeric_only=True)
        Xtr = Xtr.fillna(med)
        t0 = time.time()
        m = LinearRegression()
        m.fit(Xtr, tr.y)
        fit_s = time.time() - t0
        z = (Xtr - Xtr.mean()) / Xtr.std().replace(0, 1)
        cond = float(np.linalg.cond(z.sample(min(len(z), 200_000), random_state=0).values))
        pieces = []
        for d in (ca, te):
            p = d[["ts", "sid"]].copy()
            p["ols"] = m.predict(d[feat].fillna(med)).astype("float32")
            pieces.append(p)
        new = pd.concat(pieces, ignore_index=True)
        preds = pd.read_parquet(f)
        if "ols" in preds.columns:
            preds = preds.drop(columns=["ols"])
        preds = preds.merge(new, on=["ts", "sid"], how="left")
        preds.to_parquet(f, index=False)
        te_m = preds[preds.split == "test"]
        mae = (te_m.ols - te_m.y).abs().mean()
        mae_r = (te_m.ridge - te_m.y).abs().mean()
        cost.append(dict(h=h, fit_s=round(fit_s, 1), n_features=len(feat), n_train=len(tr),
                         cond_number=cond, test_mae_ols=mae, test_mae_ridge=mae_r))
        print("h=%d ols MAE %.3f (ridge %.3f) cond %.3g" % (h, mae, mae_r, cond), flush=True)
        del tr, ca, te, Xtr, z, preds
        gc.collect()
    pd.DataFrame(cost).to_csv(os.path.join(T.RES, "cost_ols.csv"), index=False)
    print("OLS DONE", flush=True)


if __name__ == "__main__":
    main()
