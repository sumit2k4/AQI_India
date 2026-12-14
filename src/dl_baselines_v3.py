"""Severity-weighted sequence baselines (objective- and feature-matched to RGF).

Two LSTM baselines that share the training recipe of the re-tuned LSTM of
dl_baselines_v2.py (full passes, up to 20 epochs, patience 5, Adam 1e-3 with
ReduceLROnPlateau, gradient clipping, 2 x 192 hidden, station embedding) and
differ only in the objective and the inputs:

  lstm_sw   same 168 h raw-channel window as the LSTM / TCN baselines
            (pm2.5, missing mask, at, rh, ws, calendar harmonics), trained with
            the severity-weighted L1 loss of RGF: w = min(1 + (y / 250)^2, 20)
            on the target concentration, masked for missing targets.
  lstm_swf  the same loss on a 24 h window of the engineered feature vector of
            the gradient-boosted models (train_eval.make_features: lags,
            rolling statistics, differences, leave-one-out city mean and
            anomaly, co-pollutant and meteorological covariates with their
            24 h means, calendar harmonics), z-scored on training statistics,
            missing values set to zero after scaling.

Early stopping and the learning-rate schedule use the same weighted loss on a
200k-sample subset of the calibration year. Predictions are z-scored targets
mapped back to ug/m3.

    python src/dl_baselines_v3.py --models lstm_sw          # one model per process
    python src/dl_baselines_v3.py --models lstm_swf
    python src/dl_baselines_v3.py --merge                   # append to preds files

Rolling-origin fold: add --train-end 2022-12-31 --cal-year 2023 --test-year 2024.
Outputs: results/dlv3_<name>_{cal,test}.npy, results/dl_curves_v3_<name>.csv,
results/cost_dl_v3_<name>.csv; --merge writes results/dl_curves_v3.csv and
results/cost_dl_v3.csv and appends lstm_sw / lstm_swf to results/preds_h{h}.parquet.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dl_baselines as D  # noqa: E402
import dl_baselines_v2 as V2  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HORIZONS = D.HORIZONS
EPOCHS, PATIENCE, BATCH, SEED = 20, 5, 512, 42
LOOKF = 24            # feature-window length of lstm_swf
SEV_ANCHOR, SEV_CAP = 250.0, 20.0
torch.manual_seed(SEED)
np.random.seed(SEED)

SPLITS = dict(train_start="2019-01-08", train_end="2023-12-31", cal_year=2024, test_year=2025)


def sev_weight(y_raw):
    return torch.clamp(1.0 + (y_raw / SEV_ANCHOR) ** 2, max=SEV_CAP)


def weighted_l1(out, yb, mask, mu, sd):
    y_raw = yb * sd + mu
    w = sev_weight(y_raw)
    err = (out - yb).abs()
    return (w[mask] * err[mask]).sum() / w[mask].sum().clamp(min=1e-6)


class LSTMNetF(nn.Module):
    """LSTM over the engineered feature window (2 x 192, dropout 0.2)."""

    def __init__(self, nfeat, nstation, nh=192, emb=8):
        super().__init__()
        self.emb = nn.Embedding(nstation, emb)
        self.rnn = nn.LSTM(nfeat, nh, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(nh + emb, 64), nn.ReLU(),
                                  nn.Linear(64, len(HORIZONS)))

    def forward(self, x, sid):
        o, _ = self.rnn(x)
        return self.head(torch.cat([o[:, -1], self.emb(sid)], dim=1))


# ----------------------------------------------------------------- inputs
def feature_array(idx, sids, smap, tr_mask):
    """(station, time, feature) array of the engineered features, z-scored on the
    training hours; NaN -> 0 after scaling. Features that depend on the station
    identity (sid_code) are dropped: the network has its own station embedding."""
    import train_eval as T
    df = pd.read_parquet(os.path.join(PROC, "hourly_pm25.parquet"))
    T.meta_sid = df[["sid", "city"]].drop_duplicates()
    panels, full_idx = T.build_base(df)
    assert len(full_idx) == len(idx) and full_idx[0] == idx[0]
    data = T.make_features(panels, full_idx, 1)
    del panels, df
    gc.collect()
    feat = [c for c in data.columns if c not in ("y", "ts", "sid", "city", "sid_code")]
    F = np.full((len(sids), len(idx), len(feat)), np.nan, dtype="float32")
    tpos = pd.Series(np.arange(len(idx)), index=idx)
    ti = tpos.reindex(data.ts).values
    si = data.sid.map(smap).values
    F[si, ti, :] = data[feat].values.astype("float32")
    del data
    gc.collect()
    trv = F[:, tr_mask, :].reshape(-1, len(feat))
    mu = np.nanmean(trv, axis=0)
    sd = np.nanstd(trv, axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-6)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    del trv
    F -= mu
    F /= sd
    F[np.isnan(F)] = 0.0
    print("feature array:", F.shape, "features:", len(feat), flush=True)
    return F, feat


def batch_feat(X, F, pairs, mu, sd):
    s, t = pairs[:, 0], pairs[:, 1]
    tt = t[:, None] + np.arange(-LOOKF + 1, 1)[None, :]
    xb = F[s[:, None], tt]
    ys = np.full((len(pairs), len(HORIZONS)), np.nan, dtype="float32")
    for j, h in enumerate(HORIZONS):
        th = np.clip(t + h, 0, X.shape[1] - 1)
        ys[:, j] = (X[s, th, 0] - mu) / sd
    return xb, s.astype("int64"), ys


def build_inputs(sp):
    X, idx, sids, smap = D.build_arrays()
    tr_mask = (idx >= sp["train_start"]) & (idx <= sp["train_end"])
    pm_tr = X[:, tr_mask, 0]
    mu, sd = np.nanmean(pm_tr), np.nanstd(pm_tr)
    med = np.nanmedian(X, axis=(0, 1))
    Xf = np.empty((X.shape[0], X.shape[1], 5), dtype="float32")
    Xf[:, :, 1] = np.isnan(X[:, :, 0]).astype("float32")
    for kk, m0, s0 in [(0, mu, sd), (1, np.nanmean(X[:, :, 1]), np.nanstd(X[:, :, 1])),
                       (2, np.nanmean(X[:, :, 2]), np.nanstd(X[:, :, 2])),
                       (3, np.nanmean(X[:, :, 3]), np.nanstd(X[:, :, 3]))]:
        v = X[:, :, kk].copy()
        v[np.isnan(v)] = med[kk]
        Xf[:, :, 0 if kk == 0 else kk + 1] = (v - m0) / max(s0, 1e-6)
    cy, ty = sp["cal_year"], sp["test_year"]
    tr_pairs = D.make_samples(X, idx, (sp["train_start"], sp["train_end"][:4] + "-12-30"))
    ca_pairs = D.make_samples(X, idx, ("%d-01-01" % cy, "%d-12-30" % cy))
    te_pairs = D.make_samples(X, idx, ("%d-01-01" % ty, "%d-12-30" % ty))
    print("pairs train/cal/test:", len(tr_pairs), len(ca_pairs), len(te_pairs), flush=True)
    return X, Xf, idx, sids, smap, mu, sd, tr_mask, tr_pairs, ca_pairs, te_pairs


# ----------------------------------------------------------------- training
def run_model(name, net, make_batch, X, tr_pairs, ca_pairs, te_pairs, mu, sd, curves, cost):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    nparams = sum(p.numel() for p in net.parameters())
    best, bad, t0 = np.inf, 0, time.time()
    ca_sub = ca_pairs[np.random.choice(len(ca_pairs), min(200_000, len(ca_pairs)), replace=False)]
    ckpt = os.path.join(RES, name + "_ckpt.pt")
    start, done = 0, False
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=DEV, weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        start, best, bad, done = c["epoch"], c["best"], c["bad"], c["done"]
        curves[:] = c["curves"]; t0 -= c["elapsed"]
        np.random.set_state(c["np_rng"]); torch.set_rng_state(c["torch_rng"].cpu())
        print("%s resumed after epoch %d (best %.4f, bad %d)" % (name, start, best, bad), flush=True)
    for ep in range(start, EPOCHS if not done else start):
        net.train()
        perm = np.random.permutation(len(tr_pairs))
        tl, nb = 0.0, 0
        for i in range(0, len(perm), BATCH):
            xb, sb, yb = make_batch(tr_pairs[perm[i:i + BATCH]])
            xb = torch.from_numpy(xb).to(DEV); sb = torch.from_numpy(sb).to(DEV)
            yb = torch.from_numpy(yb).to(DEV)
            mask = ~torch.isnan(yb)
            yb0 = torch.nan_to_num(yb)
            out = net(xb, sb)
            loss = weighted_l1(out, yb0, mask, mu, sd)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tl += loss.item(); nb += 1
        net.eval(); vl, vb = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(ca_sub), BATCH):
                xb, sb, yb = make_batch(ca_sub[i:i + BATCH])
                xb = torch.from_numpy(xb).to(DEV); sb = torch.from_numpy(sb).to(DEV)
                yb = torch.from_numpy(yb).to(DEV)
                mask = ~torch.isnan(yb)
                vl += weighted_l1(net(xb, sb), torch.nan_to_num(yb), mask, mu, sd).item(); vb += 1
        tr_l, va_l = tl / max(nb, 1), vl / max(vb, 1)
        sched.step(va_l)
        curves.append(dict(model=name, epoch=ep + 1, train_loss=tr_l, val_loss=va_l,
                           lr=opt.param_groups[0]["lr"]))
        print("%s epoch %d train %.4f val %.4f lr %.2e (%.0f s)" % (
            name, ep + 1, tr_l, va_l, opt.param_groups[0]["lr"], time.time() - t0), flush=True)
        pd.DataFrame(curves).to_csv(os.path.join(RES, "dl_curves_v3_%s.csv" % name), index=False)
        if va_l < best - 1e-4:
            best, bad = va_l, 0
            torch.save(net.state_dict(), os.path.join(RES, name + ".pt"))
        else:
            bad += 1
        done = bad >= PATIENCE
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep + 1, best=best, bad=bad, done=done, curves=list(curves),
                        elapsed=time.time() - t0, np_rng=np.random.get_state(),
                        torch_rng=torch.get_rng_state()), ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        if done:
            print("early stop", flush=True); break
    fit_s = time.time() - t0
    net.load_state_dict(torch.load(os.path.join(RES, name + ".pt"), map_location=DEV))
    net.eval()
    outs, t_inf = {}, 0.0
    for tag, pairs in (("cal", ca_pairs), ("test", te_pairs)):
        preds = np.zeros((len(pairs), len(HORIZONS)), dtype="float32")
        with torch.no_grad():
            for i in range(0, len(pairs), BATCH):
                xb, sb, _ = make_batch(pairs[i:i + BATCH])
                t1 = time.time()
                out = net(torch.from_numpy(xb).to(DEV), torch.from_numpy(sb).to(DEV))
                preds[i:i + BATCH] = out.cpu().numpy()
                t_inf += time.time() - t1
        outs[tag] = preds * sd + mu
    cost.append(dict(model=name, fit_s=round(fit_s, 1), pred_s=round(t_inf, 1),
                     n_params=int(nparams), n_train=len(tr_pairs), best_val=best))
    return outs


def train(models, sp):
    print("device:", DEV, flush=True)
    X, Xf, idx, sids, smap, mu, sd, tr_mask, tr_pairs, ca_pairs, te_pairs = build_inputs(sp)
    hourv, monv = idx.hour.values, idx.month.values
    for name in models:
        if os.path.exists(os.path.join(RES, "dlv3_%s_test.npy" % name)):
            print(name, "already trained, skipping", flush=True)
            continue
        if name == "lstm_sw":
            net = D.LSTMNet(V2.NFEAT, len(sids), nh=192).to(DEV)

            def make_batch(pairs):
                return V2.batch_fast(X, Xf, pairs, mu, sd, hourv, monv)
        elif name == "lstm_swf":
            F, feat = feature_array(idx, sids, smap, tr_mask)
            net = LSTMNetF(F.shape[2], len(sids)).to(DEV)

            def make_batch(pairs):
                return batch_feat(X, F, pairs, mu, sd)
        else:
            raise SystemExit("unknown model " + name)
        curves, cost = [], []
        outs = run_model(name, net, make_batch, X, tr_pairs, ca_pairs, te_pairs, mu, sd, curves, cost)
        pd.DataFrame(curves).to_csv(os.path.join(RES, "dl_curves_v3_%s.csv" % name), index=False)
        pd.DataFrame(cost).to_csv(os.path.join(RES, "cost_dl_v3_%s.csv" % name), index=False)
        for tag in ("cal", "test"):
            np.save(os.path.join(RES, "dlv3_%s_%s.npy" % (name, tag)), outs[tag])
        print(name, "saved", flush=True)
    print("DL V3 TRAIN DONE", models, flush=True)


def merge(sp):
    X, idx, sids, smap = D.build_arrays()
    cy, ty = sp["cal_year"], sp["test_year"]
    ca_pairs = D.make_samples(X, idx, ("%d-01-01" % cy, "%d-12-30" % cy))
    te_pairs = D.make_samples(X, idx, ("%d-01-01" % ty, "%d-12-30" % ty))
    inv = {i: s for s, i in smap.items()}
    names = [n for n in ("lstm_sw", "lstm_swf")
             if os.path.exists(os.path.join(RES, "dlv3_%s_test.npy" % n))]
    results = {n: {tag: np.load(os.path.join(RES, "dlv3_%s_%s.npy" % (n, tag)))
                   for tag in ("cal", "test")} for n in names}
    for j, h in enumerate(HORIZONS):
        f = os.path.join(RES, "preds_h%d.parquet" % h)
        preds = pd.read_parquet(f)
        for name in names:
            frames = []
            for tag, pairs in (("cal", ca_pairs), ("test", te_pairs)):
                frames.append(pd.DataFrame({"ts": idx[pairs[:, 1]],
                                            "sid": [inv[s] for s in pairs[:, 0]],
                                            name: results[name][tag][:, j]}))
            col = pd.concat(frames, ignore_index=True)
            if name in preds.columns:
                preds = preds.drop(columns=[name])
            preds = preds.merge(col, on=["ts", "sid"], how="left")
        preds.to_parquet(f, index=False)
        print("appended", names, "to", f, flush=True)
    pd.concat([pd.read_csv(os.path.join(RES, "dl_curves_v3_%s.csv" % n)) for n in names],
              ignore_index=True).to_csv(os.path.join(RES, "dl_curves_v3.csv"), index=False)
    pd.concat([pd.read_csv(os.path.join(RES, "cost_dl_v3_%s.csv" % n)) for n in names],
              ignore_index=True).to_csv(os.path.join(RES, "cost_dl_v3.csv"), index=False)
    print("DL V3 MERGE DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lstm_sw,lstm_swf")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--train-start", default=SPLITS["train_start"])
    ap.add_argument("--train-end", default=SPLITS["train_end"])
    ap.add_argument("--cal-year", type=int, default=SPLITS["cal_year"])
    ap.add_argument("--test-year", type=int, default=SPLITS["test_year"])
    a = ap.parse_args()
    sp = dict(train_start=a.train_start, train_end=a.train_end, cal_year=a.cal_year, test_year=a.test_year)
    if a.merge:
        merge(sp)
    else:
        train([m.strip() for m in a.models.split(",") if m.strip()], sp)


if __name__ == "__main__":
    main()
