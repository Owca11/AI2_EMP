r"""
Stage 8: test the project's central claim properly.

Script 08 compared the clustered and random splits by asking whether their
confidence intervals overlapped. That is a weak test -- two overlapping
intervals can still hide a real difference -- because the two splits have
DIFFERENT test sets and cannot be paired.

This script fixes that. For each of N random seeds it builds BOTH a
clustered split and a random split, trains the same model on each, and
records the two scores. Because both come from the same seed they form a
pair, so the gap can be tested directly, seed by seed.

It also removes the other problem: XGBoost's own randomness moved the score
by about 0.006 between scripts 07 and 08, which is half the effect size.
Averaging over seeds makes that go away.

Output: mean ROC-AUC on each split, the mean gap, and a confidence interval
for the gap built from the paired per-seed differences.

Usage:
  .venv\Scripts\python.exe 09_repeated_splits.py
  .venv\Scripts\python.exe 09_repeated_splits.py --repeats 20
"""

import argparse
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amp_common as C

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = CLUSTER_TSV = REPORT = EMB_PREFIX = None


def set_paths(tag):
    global SPLITS, CLUSTER_TSV, REPORT, EMB_PREFIX
    suf = f"_{tag}" if tag else ""
    SPLITS = os.path.join("data", f"splits{suf}.csv")
    CLUSTER_TSV = os.path.join("data", f"mmseqs{suf}", "clu_cluster.tsv")
    REPORT = os.path.join("data", f"repeated_splits_report{suf}.txt")
    EMB_PREFIX = f"esm2{suf}_"


set_paths("")


def load_05():
    """05_cluster_split.py cannot be imported by name (starts with a digit)."""
    path = os.path.join(HERE, "05_cluster_split.py")
    spec = importlib.util.spec_from_file_location("cs", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fit_xgb(Xtr, ytr, seed):
    from xgboost import XGBClassifier
    spw = max((ytr == 0).sum(), 1) / max((ytr == 1).sum(), 1)
    m = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                      scale_pos_weight=spw, eval_metric="logloss",
                      random_state=seed, n_jobs=0, tree_method="hist")
    m.fit(Xtr, ytr)
    return m


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    if len(set(y.tolist())) < 2:
        return float("nan")
    return roc_auc_score(y, p)


def ci(vals):
    v = np.asarray([x for x in vals if not np.isnan(x)])
    if len(v) < 2:
        return float("nan"), float("nan")
    # t-interval on the mean of the per-seed values
    m, s = v.mean(), v.std(ddof=1)
    half = 1.96 * s / np.sqrt(len(v))
    return m - half, m + half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--tag", default="",
                    help='"" for activity, "tox" for toxicity')
    args = ap.parse_args()
    set_paths(args.tag)

    if not os.path.exists(CLUSTER_TSV):
        print(f"{CLUSTER_TSV} not found. Run 05_cluster_split.py first.")
        return 1

    cs = load_05()
    rows_raw = C.load_splits(SPLITS)
    member_to_rep = cs.read_clusters(CLUSTER_TSV)

    # 05's split functions want dicts with id/label
    rows = [{"id": r["id"], "sequence": r["sequence"],
             "label": int(r["label"])} for r in rows_raw]
    Xp, y = C.physchem_matrix(rows_raw)
    idx_of = {r["id"]: i for i, r in enumerate(rows)}

    feature_sets = [("physchem", Xp)]
    for f in sorted(os.listdir("data")):
        if f.startswith(EMB_PREFIX) and f.endswith(".npy"):
            Xe = np.load(os.path.join("data", f))
            if Xe.shape[0] == len(rows):
                tag = f[len(EMB_PREFIX):-4]
                feature_sets.append((f"ESM {tag} + physchem",
                                     np.hstack([Xe, Xp])))

    L = []
    L.append(f"repeats: {args.repeats}   test fraction: {args.test_frac}")
    L.append(f"peptides: {len(rows)}   clusters: "
             f"{len(set(member_to_rep.values()))}")
    L.append(f"feature sets: {[n for n, _ in feature_sets]}")
    L.append("")
    L.append("Each seed produces one clustered split AND one random split,")
    L.append("so the two scores form a pair and the gap can be tested.")

    store = {n: {"clustered": [], "random": [], "gap": [], "leak": []}
             for n, _ in feature_sets}

    for rep in range(args.repeats):
        seed = 1000 + rep
        tr_c, te_c, _ = cs.split_by_cluster(rows, member_to_rep,
                                            args.test_frac, seed)
        tr_r, te_r = cs.random_split(rows, args.test_frac, seed)
        hit, n_te = cs.leakage(tr_r, te_r, member_to_rep)
        leak = 100.0 * hit / max(n_te, 1)

        masks = {}
        for lab, (tr, te) in (("clustered", (tr_c, te_c)),
                              ("random", (tr_r, te_r))):
            m = np.zeros(len(rows), dtype=bool)
            for r in tr:
                m[idx_of[r["id"]]] = True
            masks[lab] = m

        line = [f"  seed {seed}  random-split leakage {leak:5.1f}%"]
        for name, X in feature_sets:
            scores = {}
            for lab in ("clustered", "random"):
                trm = masks[lab]
                mdl = fit_xgb(X[trm], y[trm], seed)
                scores[lab] = auc(y[~trm], mdl.predict_proba(X[~trm])[:, 1])
            gap = scores["random"] - scores["clustered"]
            store[name]["clustered"].append(scores["clustered"])
            store[name]["random"].append(scores["random"])
            store[name]["gap"].append(gap)
            store[name]["leak"].append(leak)
            line.append(f"    {name}: clustered {scores['clustered']:.4f}  "
                        f"random {scores['random']:.4f}  gap {gap:+.4f}")
        print("\n".join(line), flush=True)
        L.extend(line)

    L.append("")
    L.append("=" * 80)
    L.append("THE LEAKAGE EFFECT, TESTED PROPERLY")
    L.append("=" * 80)
    for name, _ in feature_sets:
        d = store[name]
        gaps = np.array(d["gap"])
        lo, hi = ci(gaps)
        L.append("")
        L.append(f"  {name} + xgboost")
        L.append(f"    clustered  {np.mean(d['clustered']):.4f} "
                 f"(sd {np.std(d['clustered'], ddof=1):.4f})")
        L.append(f"    random     {np.mean(d['random']):.4f} "
                 f"(sd {np.std(d['random'], ddof=1):.4f})")
        L.append(f"    mean gap   {gaps.mean():+.4f}  "
                 f"95% CI [{lo:+.4f}, {hi:+.4f}]")
        L.append(f"    gap positive in {int((gaps > 0).sum())}/{len(gaps)} "
                 f"seeds")
        if lo > 0:
            L.append("    -> REAL: the random split inflates the score.")
        elif hi < 0:
            L.append("    -> Reversed, which would be very odd. Check the code.")
        else:
            L.append("    -> NOT ESTABLISHED at this sample size.")
    L.append("")
    L.append(f"  mean contamination of the random split's test set: "
             f"{np.mean(store[feature_sets[0][0]]['leak']):.1f}%")
    L.append("  (the clustered split is 0% by construction)")

    L.append("")
    L.append("=" * 80
             )
    L.append("SEED NOISE, NOW MEASURED")
    L.append("=" * 80)
    for name, _ in feature_sets:
        sd = np.std(store[name]["clustered"], ddof=1)
        L.append(f"  {name:<40}sd across seeds {sd:.4f}")
    L.append("")
    L.append("  Compare this standard deviation with the effect sizes you")
    L.append("  are claiming. If an effect is smaller than the spread caused")
    L.append("  by reshuffling the data, it is not a finding -- and a single")
    L.append("  split cannot tell you which it is.")

    text = "\n".join(L)
    print("\n" + text)
    open(REPORT, "w", encoding="utf-8").write(text)
    print(f"\nWrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
