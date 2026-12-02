r"""
Stage 5: the physicochemical baseline. Build this BEFORE ESM-2.

This is the number ESM-2 has to beat. Without it you have an ROC-AUC with
no context, and no way to answer "did the protein language model actually
help, or would charge and hydrophobicity have done just as well?"

Three models, each trained on BOTH splits:
  * length-only       -- a deliberate cheat detector. If this scores well,
                         your classes differ in length and any model can
                         exploit that instead of learning biology.
  * physicochemical   -- charge, hydrophobicity, amphipathicity, composition
    + logistic regression
  * physicochemical   -- same features, gradient boosting
    + XGBoost

Usage:  .venv\Scripts\python.exe 06_features_baseline.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amp_common as C

SPLITS = REPORT = FEATURES = None


def set_paths(tag):
    global SPLITS, REPORT, FEATURES
    suf = f"_{tag}" if tag else ""
    SPLITS = os.path.join("data", f"splits{suf}.csv")
    REPORT = os.path.join("data", f"baseline_report{suf}.txt")
    FEATURES = os.path.join("data", f"physchem{suf}.npy")


set_paths("")


def fit_predict_lr(Xtr, ytr, Xte, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced",
                           random_state=seed))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m


def fit_predict_xgb(Xtr, ytr, Xte, seed=0):
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None, None
    spw = max((ytr == 0).sum(), 1) / max((ytr == 1).sum(), 1)
    m = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        scale_pos_weight=spw, eval_metric="logloss",
        random_state=seed, n_jobs=0, tree_method="hist")
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="",
                    help='"" for activity, "tox" for toxicity')
    set_paths(ap.parse_args().tag)
    if not os.path.exists(SPLITS):
        print(f"{SPLITS} not found. Run 05_cluster_split.py first.")
        return 1

    rows = C.load_splits(SPLITS)
    X, y = C.physchem_matrix(rows)
    np.save(FEATURES, X)

    L = []
    L.append(f"peptides: {len(rows)}   active: {int(y.sum())}   "
             f"inactive: {int(len(y) - y.sum())}")
    L.append(f"physicochemical features: {X.shape[1]}")
    L.append(f"saved {FEATURES}")

    results = []
    for split_col, split_name in (("split_clustered", "clustered"),
                                  ("split_random", "random")):
        tr = np.array([r[split_col] == "train" for r in rows])
        te = ~tr
        ytr, yte = y[tr], y[te]
        if len(set(yte.tolist())) < 2:
            L.append(f"\nWARNING: the {split_name} test set has only one "
                     f"class ({int(yte.sum())} active / "
                     f"{int(len(yte)-yte.sum())} inactive).")
            L.append("ROC-AUC is undefined. You need more data -- "
                     "finish the full download.")

        # The best CONSTANT predictor: always answer with the positive
        # class. By F1 this is the hardest constant baseline to beat (an
        # all-negative predictor scores F1 = 0). Its F1 is 2p/(1+p) for a
        # positive rate p, so it is high when positives dominate (activity:
        # 0.90) and low when they do not (toxicity: 0.42). Printing it keeps
        # the imbalance visible instead of hidden behind a good-looking F1.
        p = np.full(len(yte), ytr.mean())
        results.append(("all-positive (trivial)", split_name,
                        C.evaluate(yte, np.clip(p, 0.5001, 1.0))))

        # length only, as a cheat detector
        p, _ = fit_predict_lr(X[tr][:, [0]], ytr, X[te][:, [0]])
        results.append(("length only", split_name, C.evaluate(yte, p)))

        p, lr = fit_predict_lr(X[tr], ytr, X[te])
        results.append(("physchem + logreg", split_name, C.evaluate(yte, p)))

        p, xgb = fit_predict_xgb(X[tr], ytr, X[te])
        if p is None:
            L.append("\n(xgboost not installed -- skipped)")
        else:
            results.append(("physchem + xgboost", split_name,
                            C.evaluate(yte, p)))

        if split_name == "clustered" and lr is not None:
            coef = lr[-1].coef_[0]
            order = np.argsort(-np.abs(coef))[:10]
            L.append("")
            L.append("Strongest logistic-regression features "
                     "(clustered split):")
            for i in order:
                L.append(f"  {C.FEATURE_NAMES[i]:<24}{coef[i]:>+8.3f}")

    table = C.results_table(results, "PHYSICOCHEMICAL BASELINE")
    L.append(table)

    L.append("")
    L.append("=" * 86)
    L.append("LEAKAGE EFFECT (random ROC-AUC minus clustered ROC-AUC)")
    L.append("=" * 86)
    for name in ("length only", "physchem + logreg", "physchem + xgboost"):
        gap = C.leakage_gap(results, name)
        if not np.isnan(gap):
            L.append(f"  {name:<26}{gap:>+8.3f}")
    L.append("")
    L.append("A positive gap means the random split flatters the model.")
    L.append("Report the CLUSTERED column as your real performance, and the")
    L.append("gap itself as evidence that random splits mislead.")

    triv = [m for n, s, m in results
            if n == "all-positive (trivial)" and s == "clustered"]
    real = [m for n, s, m in results
            if n == "physchem + logreg" and s == "clustered"]
    if triv and real:
        L.append("")
        L.append("=" * 86)
        L.append("IS THE MODEL BEATING THE BEST CONSTANT PREDICTOR?")
        L.append("=" * 86)
        L.append(f"  trivial F1   {triv[0]['f1']:.3f}   "
                 f"model F1   {real[0]['f1']:.3f}")
        L.append(f"  trivial PR-AUC {triv[0]['pr_auc']:.3f}   "
                 f"model PR-AUC {real[0]['pr_auc']:.3f}")
        if real[0]["f1"] <= triv[0]["f1"]:
            L.append("  ^ The model's F1 is NOT better than always guessing")
            L.append("    the majority class. At this class ratio F1 and")
            L.append("    PR-AUC are")
            L.append("    near-useless. Lead with ROC-AUC and the")
            L.append("    inactive-class recall instead.")
        else:
            L.append("  ^ The model beats the trivial guess on F1.")

    lo = [m for n, s, m in results if n == "length only" and s == "clustered"]
    if lo and not np.isnan(lo[0]["roc_auc"]):
        auc = lo[0]["roc_auc"]
        L.append("")
        L.append(f"Length-only ROC-AUC on the clustered split: {auc:.3f}")
        if auc > 0.65:
            L.append("  ^ HIGH. Sequence length alone predicts your label,")
            L.append("    so a strong model may be partly a length detector.")
            L.append("    Say so in the report and compare against this.")
        else:
            L.append("  ^ Low, which is what you want: length is not a "
                     "shortcut.")

    text = "\n".join(L)
    print(text)
    open(REPORT, "w", encoding="utf-8").write(text)
    print(f"\nWrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
