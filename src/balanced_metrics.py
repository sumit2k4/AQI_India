"""City- and station-balanced accuracy, and the station-selection summary.

Pooled metrics weight every station-hour equally, so Delhi (about 40 % of the
valid hours) dominates them. This script reports, for every model column and
horizon on the test year:

  * city-balanced MAE, Severe-hour MAE and CSI(250): the unweighted mean of the
    per-city values (Severe MAE and CSI only over cities with at least MIN_SEV
    Severe hours, listed in the n_cities_sev column);
  * station-balanced versions of the same quantities;
  * Delhi-only and outside-Delhi pooled values.

It also summarises the completeness-based station selection from
results/station_inclusion.csv: per city, the number of candidate and retained
stations and the completeness of the excluded ones.

Outputs: results/balanced_metrics.csv, results/station_selection_summary.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import HORIZONS, NON_MODEL  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
THR = 250.0
MIN_SEV = 50          # minimum Severe hours for a per-group Severe MAE / CSI


def group_stats(g, col):
    e = (g[col] - g.y).abs()
    sev = g.y > THR
    pred = g[col] > THR
    tp = float((sev & pred).sum())
    fp = float((~sev & pred).sum())
    fn = float((sev & ~pred).sum())
    return dict(mae=e.mean(), n=len(g),
                mae_sev=e[sev].mean() if sev.sum() else np.nan, n_sev=int(sev.sum()),
                csi=tp / (tp + fp + fn) if tp + fp + fn else np.nan)


def balanced(te, col, key):
    rows = [group_stats(g, col) for _, g in te.groupby(key)]
    d = pd.DataFrame(rows)
    ok = d.n_sev >= MIN_SEV
    return dict(mae=d.mae.mean(), n_groups=len(d),
                mae_sev=d.mae_sev[ok].mean(), csi=d.csi[ok].mean(),
                n_groups_sev=int(ok.sum()))


def main():
    rows = []
    for h in HORIZONS:
        f = os.path.join(RES, "preds_h%d.parquet" % h)
        if not os.path.exists(f):
            continue
        df = pd.read_parquet(f)
        te = df[df.split == "test"]
        models = [c for c in te.columns if c not in NON_MODEL and te[c].dtype.kind == "f"]
        for col in models:
            t = te[te.y.notna() & te[col].notna()]
            pooled = group_stats(t, col)
            delhi = group_stats(t[t.city == "Delhi"], col)
            other = group_stats(t[t.city != "Delhi"], col)
            cb = balanced(t, col, "city")
            sb = balanced(t, col, "sid")
            rows.append(dict(
                h=h, model=col,
                pooled_mae=pooled["mae"], pooled_mae_sev=pooled["mae_sev"], pooled_csi=pooled["csi"],
                delhi_mae=delhi["mae"], delhi_mae_sev=delhi["mae_sev"], delhi_csi=delhi["csi"],
                other_mae=other["mae"], other_mae_sev=other["mae_sev"], other_csi=other["csi"],
                city_mae=cb["mae"], city_mae_sev=cb["mae_sev"], city_csi=cb["csi"],
                n_cities=cb["n_groups"], n_cities_sev=cb["n_groups_sev"],
                station_mae=sb["mae"], station_mae_sev=sb["mae_sev"], station_csi=sb["csi"],
                n_stations=sb["n_groups"], n_stations_sev=sb["n_groups_sev"]))
        print("h=%d done (%d models)" % (h, len(models)), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "balanced_metrics.csv"), index=False)
    show = out[out.h == 24].set_index("model")[
        ["pooled_mae", "city_mae", "station_mae", "pooled_mae_sev", "city_mae_sev",
         "station_mae_sev", "pooled_csi", "city_csi", "station_csi"]]
    print(show.round(3).to_string())

    f = os.path.join(RES, "station_inclusion.csv")
    if os.path.exists(f):
        si = pd.read_csv(f)
        comp = [c for c in si.columns if c.startswith("comp") or "complete" in c]
        g = si.groupby("city")
        summ = pd.DataFrame({
            "candidates": g.size(),
            "retained": g.kept.sum().astype(int)})
        summ["excluded"] = summ.candidates - summ.retained
        for c in comp:
            summ["excluded_" + c + "_median"] = si[~si.kept].groupby("city")[c].median()
            summ["retained_" + c + "_median"] = si[si.kept].groupby("city")[c].median()
        summ.reset_index().to_csv(os.path.join(RES, "station_selection_summary.csv"), index=False)
        print(summ.round(2).to_string())


if __name__ == "__main__":
    main()
