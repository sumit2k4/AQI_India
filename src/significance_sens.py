"""Sensitivity of the significance tests: bootstrap block length and multiple
comparisons.

1. Stationary block bootstrap of the MAE, Severe-hour MAE and CSI differences
   (RGF minus competitor) with mean block lengths of 72, 168 and 336 hours
   (168 h is the main setting of significance.py), B replicates each.
2. Holm step-down adjustment of the Diebold-Mariano p-values of
   results/significance.csv across the competitors tested at each horizon,
   separately for the all-hours and the Severe-hour tests.

Outputs: results/significance_blocks.csv, results/significance_holm.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import significance as S  # noqa: E402

BLOCKS = [72, 168, 336]
B = 1000
COMPETITORS = ["tcn", "lstm", "stpf", "stpf_w", "lstm2", "tcn2", "transformer",
               "lstm_sw", "lstm_swf", "ols"]


def holm(p):
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj


def main():
    rows = []
    for h in S.HORIZONS:
        fh = os.path.join(S.RES, "preds_h%d.parquet" % h)
        if not os.path.exists(fh):
            continue
        df = pd.read_parquet(fh)
        te = df[df.split == "test"].sort_values(["ts", "sid"])
        for comp in COMPETITORS:
            if comp not in te.columns:
                continue
            m = te.y.notna() & te[S.PROPOSED].notna() & te[comp].notna()
            t = te[m]
            SA = S.per_time_sums(t, S.PROPOSED)
            SB = S.per_time_sums(t, comp)
            SA, SB = SA.align(SB, join="inner")
            base = np.array(S.metrics_from_sums(SA)) - np.array(S.metrics_from_sums(SB))
            nT = len(SA)
            for blk in BLOCKS:
                rng = np.random.default_rng(S.SEED)
                boots = np.empty((B, 3))
                for b in range(B):
                    idx = S.stationary_bootstrap_idx(nT, blk, rng)
                    boots[b] = (np.array(S.metrics_from_sums(SA, idx))
                                - np.array(S.metrics_from_sums(SB, idx)))
                lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
                rows.append(dict(h=h, competitor=comp, mean_block=blk,
                                 d_mae=base[0], d_mae_lo=lo[0], d_mae_hi=hi[0],
                                 d_mae_sev=base[1], d_mae_sev_lo=lo[1], d_mae_sev_hi=hi[1],
                                 d_csi=base[2], d_csi_lo=lo[2], d_csi_hi=hi[2]))
                print("h=%d %s block=%d dMAE [%.2f,%.2f] dSev [%.1f,%.1f] dCSI [%.3f,%.3f]"
                      % (h, comp, blk, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(S.RES, "significance_blocks.csv"), index=False)

    sig = pd.read_csv(os.path.join(S.RES, "significance.csv"))
    out = []
    for h, g in sig.groupby("h"):
        g = g.copy()
        g["dm_p_all_holm"] = holm(g.dm_p_all.values)
        g["dm_p_sev_holm"] = holm(g.dm_p_sev.values)
        g["n_tests"] = len(g)
        out.append(g[["h", "competitor", "dm_p_all", "dm_p_all_holm", "dm_p_sev", "dm_p_sev_holm", "n_tests"]])
    out = pd.concat(out, ignore_index=True)
    out.to_csv(os.path.join(S.RES, "significance_holm.csv"), index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
