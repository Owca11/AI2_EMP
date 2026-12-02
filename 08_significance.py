r"""
Stage 7: are these differences real, or are they noise?

Your three headline claims all rest on small ROC-AUC differences:

  * ESM-2 beats physicochemical features by +0.012
  * a random split inflates the score by about +0.02
  * going from 35M to 150M parameters changed nothing

With 2,289 test peptides (only ~408 of them inactive), differences of
0.01-0.02 may be inside the noise. "It looks bigger" is not an argument you
can defend. This script gives each comparison a confidence interval.

METHOD: paired bootstrap. Resample the test peptides with replacement
2,000 times; for each resample compute both models' ROC-AUC on the SAME
peptides and take the difference. Pairing matters -- it removes the variance
caused by which peptides landed in the test set, which is exactly the
variance that would otherwise swamp a 0.01 effect.

If the 95% interval contains 0, you cannot claim a difference. Say so.

Usage:  .venv\Scripts\python.exe 08_significance.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amp_common as C

SPLITS = os.path.join("data", "splits.csv")
REPORT = os.path.join("data", "significance_report.txt")
N_BOOT = 2000
SEED = 0


def fit_lr(Xtr, ytr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=5000,
                                         class_weight="balanced",
                                         random_state=0))
    m.fit(Xtr, ytr)
    return m


def fit_xgb(Xtr, ytr):
    from xgboost import XGBClassifier
    spw = max((ytr == 0).sum(), 1) / max((ytr == 1).sum(), 1)
    m = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                      scale_pos_weight=spw, eval_metric="logloss",
                      random_state=0, n_jobs=0, tree_method="hist")
    m.fit(Xtr, ytr)
    return m


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    if len(set(y.tolist())) < 2:
        return float("nan")
    return roc_auc_score(y, p)


def boot_diff(y, pa, pb, rng, n=N_BOOT):
    """95% CI for auc(pa) - auc(pb) on the same peptides."""
    diffs = np.empty(n)
    idx = np.arange(len(y))
    for i in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        ys = y[s]
        if len(set(ys.tolist())) < 2:
            diffs[i] = np.nan
            continue
        diffs[i] = auc(ys, pa[s]) - auc(ys, pb[s])
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided bootstrap p-value: how often the difference flips sign
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(lo), float(hi), float(min(p, 1.0)), float(diffs.mean())


def verdict(lo, hi):
    return ("REAL (interval excludes 0)" if lo > 0 or hi < 0
            else "NOT SHOWN (interval contains 0)")


def main():
    rng = np.random.default_rng(SEED)
    rows = C.load_splits(SPLITS)
    Xp, y = C.physchem_matrix(rows)
    seqs_n = len(rows)

    L = []
    L.append(f"paired bootstrap, {N_BOOT} resamples, seed {SEED}")
    L.append(f"peptides: {seqs_n}")

    # find whichever ESM caches exist
    caches = sorted(f for f in os.listdir("data")
                    if f.startswith("esm2_") and f.endswith(".npy"))
    if not caches:
        L.append("\nNo ESM embeddings cached. Run 07_esm_model.py first.")
        print("\n".join(L))
        return 1
    L.append(f"ESM caches found: {', '.join(caches)}")

    emb = {}
    for c in caches:
        X = np.load(os.path.join("data", c))
        if X.shape[0] != seqs_n:
            L.append(f"  skipping {c}: {X.shape[0]} rows, expected {seqs_n}")
            continue
        tag = c[len("esm2_"):-4]
        emb[tag] = X
        L.append(f"  {tag}: dim {X.shape[1]}")

    tr = np.array([r["split_clustered"] == "train" for r in rows])
    te = ~tr
    ytr, yte = y[tr], y[te]
    L.append(f"clustered test set: {len(yte)} peptides, "
             f"{int(yte.sum())} active, {int(len(yte)-yte.sum())} inactive")

    # ---- predictions for every candidate, on the clustered split ----
    preds = {}
    preds["physchem + xgboost"] = fit_xgb(Xp[tr], ytr).predict_proba(Xp[te])[:, 1]
    preds["physchem + logreg"] = fit_lr(Xp[tr], ytr).predict_proba(Xp[te])[:, 1]
    for tag, Xe in emb.items():
        Xb = np.hstack([Xe, Xp])
        preds[f"ESM {tag} + xgboost"] = \
            fit_xgb(Xe[tr], ytr).predict_proba(Xe[te])[:, 1]
        preds[f"ESM {tag} + physchem + xgboost"] = \
            fit_xgb(Xb[tr], ytr).predict_proba(Xb[te])[:, 1]

    L.append("")
    L.append("=" * 82)
    L.append("POINT ESTIMATES (clustered split)")
    L.append("=" * 82)
    for k in sorted(preds, key=lambda k: -auc(yte, preds[k])):
        L.append(f"  {k:<42}{auc(yte, preds[k]):.4f}")

    # ---- comparison 1: does ESM-2 beat physicochemical features? ----
    L.append("")
    L.append("=" * 82)
    L.append("1. DOES ESM-2 BEAT PHYSICOCHEMICAL FEATURES?")
    L.append("=" * 82)
    base = "physchem + xgboost"
    for k in sorted(preds):
        if k == base or not k.startswith("ESM"):
            continue
        lo, hi, p, mean = boot_diff(yte, preds[k], preds[base], rng)
        L.append(f"  {k}")
        L.append(f"    minus {base}: {mean:+.4f}  "
                 f"95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.3f}")
        L.append(f"    -> {verdict(lo, hi)}")

    # ---- comparison 2: does model size matter? ----
    esm_xgb = sorted(k for k in preds
                     if k.startswith("ESM") and k.endswith("+ xgboost")
                     and "physchem" not in k)
    if len(esm_xgb) >= 2:
        L.append("")
        L.append("=" * 82)
        L.append("2. DOES ESM-2 MODEL SIZE MATTER?")
        L.append("=" * 82)
        for i in range(len(esm_xgb)):
            for j in range(i + 1, len(esm_xgb)):
                a, b = esm_xgb[j], esm_xgb[i]
                lo, hi, p, mean = boot_diff(yte, preds[a], preds[b], rng)
                L.append(f"  {a}")
                L.append(f"    minus {b}: {mean:+.4f}  "
                         f"95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.3f}")
                L.append(f"    -> {verdict(lo, hi)}")
    else:
        L.append("")
        L.append("2. Only one ESM model cached -- run 07 with --model")
        L.append("   facebook/esm2_t30_150M_UR50D to compare sizes.")

    # ---- comparison 3: the leakage effect ----
    L.append("")
    L.append("=" * 82)
    L.append("3. IS THE LEAKAGE EFFECT REAL?")
    L.append("=" * 82)
    L.append("  Two DIFFERENT test sets, so this cannot be paired. Each")
    L.append("  interval is the spread of one split's own ROC-AUC; they are")
    L.append("  compared by whether the intervals overlap, which is a")
    L.append("  weaker test than the paired ones above.")
    trr = np.array([r["split_random"] == "train" for r in rows])
    ter = ~trr
    for name, X in (("physchem", Xp),) + tuple(
            (f"ESM {t}+physchem", np.hstack([Xe, Xp]))
            for t, Xe in emb.items()):
        out = []
        for split_tr, split_te, lab in ((tr, te, "clustered"),
                                        (trr, ter, "random")):
            m = fit_xgb(X[split_tr], y[split_tr])
            p = m.predict_proba(X[split_te])[:, 1]
            yy = y[split_te]
            a = auc(yy, p)
            # bootstrap the AUC itself
            vals = []
            idx = np.arange(len(yy))
            for _ in range(500):
                s = rng.choice(idx, size=len(idx), replace=True)
                if len(set(yy[s].tolist())) > 1:
                    vals.append(auc(yy[s], p[s]))
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out.append((lab, a, lo, hi))
        L.append("")
        L.append(f"  {name} + xgboost")
        for lab, a, lo, hi in out:
            L.append(f"    {lab:<10}{a:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
        gap = out[1][1] - out[0][1]
        overlap = not (out[1][2] > out[0][3] or out[0][2] > out[1][3])
        L.append(f"    gap (random - clustered): {gap:+.4f}")
        L.append(f"    -> intervals {'OVERLAP, gap not established' if overlap else 'are separate, gap looks real'}")

    L.append("")
    L.append("=" * 82)
    L.append("HOW TO WRITE THIS UP")
    L.append("=" * 82)
    L.append("  Quote the interval, not just the point estimate. An interval")
    L.append("  containing 0 is a finding: it says the effect everyone")
    L.append("  assumes is there is too small to detect with this much data.")
    L.append("  That is a stronger claim than a number with no error bar.")

    text = "\n".join(L)
    print(text)
    open(REPORT, "w", encoding="utf-8").write(text)
    print(f"\nWrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
