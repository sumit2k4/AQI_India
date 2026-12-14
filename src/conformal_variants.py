"""Conformal calibration variants and event-conditional interval evaluation.

Extends conformal.py (which calibrates on the whole calibration year and
reports coverage by issue-time regime) in three ways:

1. Disjoint selection and calibration subsets. The calibration year is cut into
   alternating 7-day blocks counted from 1 January; configuration selection (the candidate scoring of
   evaluate.select_proposed) uses the odd blocks only and the conformal
   corrections use the even blocks only, so no observation serves both
   purposes. Both halves contain every season. The swapped assignment is also
   reported as a check. results/proposed_split.json records the selection.
2. Stratification of the regime-conditional correction by the gate's three
   regimes (boundaries 60 and 250 ug/m3, "mond3") next to the four official
   AQI bands (60, 120, 250; "mond", as in the paper).
3. Evaluation conditioned on the target rather than on the issue time: coverage,
   median and mean width and the interval score (Winkler score at alpha = 0.10)
   by issue-time regime, by target regime (observed concentration at t + h),
   and on the escalation, decay and sustained-Severe transition subsets.

Output: results/conformal_variants.csv with one row per
        h x calibration set x method x group type x group.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal import ALPHA, BINS, BIN_NAMES, HORIZONS, POINT, QHI, QLO, RES, qhat  # noqa: E402

BINS3 = [-np.inf, 60, 250, np.inf]
BIN3_NAMES = ["<=60", "60-250", ">250"]
CANDIDATES = ["rgdf", "rgdf_nogate", "rgdf_nodecomp", "stpf_w"]
MIN_BIN = 50


def week_parity(ts):
    """0 / 1 for alternating 7-day blocks counted from the first calibration hour."""
    t0 = pd.Timestamp(year=ts.min().year, month=1, day=1)
    return (((ts - t0).dt.days) // 7) % 2


def calibrate(cal, te, strata_cal, strata_te, names):
    """Return a dict of (lo, hi) test intervals for scp, cqr and the stratified CQR."""
    out = {}
    r = np.abs(cal.y - cal[POINT])
    q = qhat(r.values, ALPHA)
    out["scp"] = (te[POINT] - q, te[POINT] + q)
    e = np.maximum(cal[QLO] - cal.y, cal.y - cal[QHI])
    q_cqr = qhat(e.values, ALPHA)
    out["cqr"] = (te[QLO] - q_cqr, te[QHI] + q_cqr)
    lo = pd.Series(np.nan, index=te.index)
    hi = pd.Series(np.nan, index=te.index)
    for b in names:
        cb = cal[strata_cal == b]
        tb = strata_te == b
        if len(cb) < MIN_BIN:
            qb = q_cqr
        else:
            eb = np.maximum(cb[QLO] - cb.y, cb.y - cb[QHI])
            qb = qhat(eb.values, ALPHA)
        lo[tb] = te.loc[tb, QLO] - qb
        hi[tb] = te.loc[tb, QHI] + qb
    return out, (lo, hi)


def score(te, lo, hi):
    lo = lo.clip(lower=0)
    cover = (te.y >= lo) & (te.y <= hi)
    width = hi - lo
    pen = (2.0 / ALPHA) * (np.maximum(lo - te.y, 0) + np.maximum(te.y - hi, 0))
    return cover, width, width + pen


def evaluate(te, lo, hi, groups):
    cover, width, isc = score(te, lo, hi)
    rows = []
    for gtype, g in groups:
        for name, m in g:
            if m.sum() == 0:
                continue
            rows.append(dict(group_type=gtype, group=name, coverage=100 * cover[m].mean(),
                             width_median=width[m].median(), width_mean=width[m].mean(),
                             interval_score=isc[m].mean(), n=int(m.sum())))
    return rows


def select_on(cal_sets):
    """Candidate scoring of evaluate.select_proposed restricted to given rows."""
    scores = {}
    for h, ca in cal_sets:
        present = [c for c in CANDIDATES if c in ca.columns]
        m_all, m_sev = {}, {}
        for c in present:
            m = ca.y.notna() & ca[c].notna()
            m_all[c] = float((ca[c][m] - ca.y[m]).abs().mean())
            sv = ca[ca.y > 250]
            ms = sv.y.notna() & sv[c].notna()
            m_sev[c] = float((sv[c][ms] - sv.y[ms]).abs().mean())
        for c in present:
            scores[c] = scores.get(c, 0.0) + m_all[c] / min(m_all.values()) + m_sev[c] / min(m_sev.values())
    return scores


def main():
    rows, sel_odd, sel_full = [], [], []
    for h in HORIZONS:
        df = pd.read_parquet(os.path.join(RES, "preds_h%d.parquet" % h))
        cal_all = df[df.split == "cal"].copy()
        cal_all["parity"] = week_parity(cal_all.ts)
        sel_full.append((h, cal_all))
        sel_odd.append((h, cal_all[cal_all.parity == 1]))
        cal_all = cal_all.dropna(subset=["y", QLO, QHI, POINT])
        te = df[df.split == "test"].dropna(subset=["y", QLO, QHI, POINT]).copy()
        reg4_te = pd.cut(te.persistence, BINS, labels=BIN_NAMES)
        reg3_te = pd.cut(te.persistence, BINS3, labels=BIN3_NAMES)
        tgt4 = pd.cut(te.y, BINS, labels=BIN_NAMES)
        x0 = te.persistence
        groups = [
            ("overall", [("overall", pd.Series(True, index=te.index))]),
            ("issue_regime", [(b, reg4_te == b) for b in BIN_NAMES]),
            ("target_regime", [(b, tgt4 == b) for b in BIN_NAMES]),
            ("transition", [("escalation", (x0 <= 250) & (te.y > 250)),
                            ("decay", (x0 > 250) & (te.y <= 250)),
                            ("sustained", (x0 > 250) & (te.y > 250))]),
        ]
        for calset, cal in (("full", cal_all),
                            ("even_blocks", cal_all[cal_all.parity == 0]),
                            ("odd_blocks", cal_all[cal_all.parity == 1])):
            reg4_cal = pd.cut(cal.persistence, BINS, labels=BIN_NAMES)
            reg3_cal = pd.cut(cal.persistence, BINS3, labels=BIN3_NAMES)
            base, mond = calibrate(cal, te, reg4_cal, reg4_te, BIN_NAMES)
            _, mond3 = calibrate(cal, te, reg3_cal, reg3_te, BIN3_NAMES)
            methods = dict(raw=(te[QLO], te[QHI]), scp=base["scp"], cqr=base["cqr"],
                           mond=mond, mond3=mond3)
            for meth, (lo, hi) in methods.items():
                for r in evaluate(te, lo, hi, groups):
                    rows.append(dict(h=h, calset=calset, n_cal=len(cal), method=meth, **r))
        print("h=%d done" % h, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "conformal_variants.csv"), index=False)

    s_odd, s_full = select_on(sel_odd), select_on(sel_full)
    chosen = min(s_odd, key=s_odd.get)
    with open(os.path.join(RES, "proposed_split.json"), "w") as f:
        json.dump(dict(col=chosen, selection_rows="odd_blocks", scores_odd_blocks=s_odd,
                       scores_full_year=s_full, full_year_choice=min(s_full, key=s_full.get)), f, indent=1)
    print("selection on odd blocks:", chosen, s_odd)
    print("selection on full year :", min(s_full, key=s_full.get), s_full)

    sel = out[(out.h == 24) & (out.group_type.isin(["issue_regime", "target_regime", "transition"]))
              & (out.method.isin(["cqr", "mond", "mond3"]))]
    print(sel.pivot_table(index=["group_type", "group"], columns=["calset", "method"],
                          values="coverage").round(1).to_string())


if __name__ == "__main__":
    main()
