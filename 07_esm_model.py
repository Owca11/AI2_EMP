r"""
Stage 6: ESM-2 embeddings as features, and the comparison that matters.

Answers the question your Lean Canvas asks: does a protein language model
beat charge and hydrophobicity? It trains four things on BOTH splits, with
the identical evaluation code used for the baseline:

    physchem only        (the baseline, repeated here for one clean table)
    ESM-2 only
    ESM-2 + physchem     (do they carry different information?)

Embeddings are cached to data/esm2_<model>.npy. The first run costs a few
minutes; every run after that is seconds. Iterate on the classifier, never
on the language model.

It then trains a FINAL model on all the data and saves it to models/ for
the Streamlit app. That final model deliberately has no honest test score --
there is nothing left to test it on. The numbers you report come from the
clustered split above, not from the deployed model.

Usage:
  .venv\Scripts\python.exe 07_esm_model.py
  .venv\Scripts\python.exe 07_esm_model.py --model facebook/esm2_t30_150M_UR50D
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amp_common as C

SPLITS = REPORT = None
MODELS = "models"
HEAD = "activity"


def set_paths(tag):
    global SPLITS, REPORT, HEAD
    suf = f"_{tag}" if tag else ""
    SPLITS = os.path.join("data", f"splits{suf}.csv")
    REPORT = os.path.join("data", f"esm_report{suf}.txt")
    HEAD = tag if tag else "activity"


set_paths("")
BATCH = 16          # measured sweet spot on a 6-thread CPU; --batch overrides


def _sidecar(cache):
    return cache + ".seqs.txt"


def _backfill_sidecars(tag_suffix):
    """Earlier runs saved caches without a sequence list. Their row order is
    the order of the splits file they were built from, so rebuild the
    sidecar from it. Only done when the row counts match exactly."""
    import csv as _csv
    base = os.path.join("data", f"splits{tag_suffix}.csv")
    if not os.path.exists(base):
        return
    seqs = [r["sequence"] for r in _csv.DictReader(open(base, encoding="utf-8"))]
    for f in os.listdir("data"):
        if not (f.startswith("esm2_") and f.endswith(".npy")):
            continue
        cache = os.path.join("data", f)
        if os.path.exists(_sidecar(cache)):
            continue
        try:
            n = np.load(cache, mmap_mode="r").shape[0]
        except Exception:
            continue
        if n == len(seqs):
            open(_sidecar(cache), "w", encoding="utf-8").write("\n".join(seqs))


def _reuse(seqs, model_tag, log):
    """Assemble embeddings for THESE sequences out of any cache of the same
    ESM model that already covers them. The toxicity set is a subset of the
    activity set, so this usually avoids re-embedding entirely -- which for
    the 650M model is 22 minutes saved."""
    want = set(seqs)
    for f in sorted(os.listdir("data")):
        if not (f.endswith(".npy") and model_tag in f):
            continue
        cache = os.path.join("data", f)
        side = _sidecar(cache)
        if not os.path.exists(side):
            continue
        have = open(side, encoding="utf-8").read().split("\n")
        X = np.load(cache)
        if X.shape[0] != len(have):
            continue
        idx = {}
        for i, s in enumerate(have):
            idx.setdefault(s, i)
        if not want.issubset(idx.keys()):
            continue
        log.append(f"  reused embeddings from {cache} "
                   f"({len(seqs)} of {X.shape[0]} rows) -- no recomputation")
        return np.vstack([X[idx[s]] for s in seqs]).astype(np.float32)
    return None


def embed_all(seqs, model_name, cache, log, batch=BATCH):
    if os.path.exists(cache):
        X = np.load(cache)
        if X.shape[0] == len(seqs):
            log.append(f"  loaded cached embeddings from {cache} "
                       f"{X.shape}")
            if not os.path.exists(_sidecar(cache)):
                open(_sidecar(cache), "w", encoding="utf-8").write(
                    "\n".join(seqs))
            return X
        log.append(f"  cache {cache} has {X.shape[0]} rows but there are "
                   f"{len(seqs)} peptides -- looking for a reusable cache")
    _backfill_sidecars("")
    reused = _reuse(seqs, os.path.basename(cache).replace("esm2_", "")
                    .replace(".npy", ""), log)
    if reused is not None:
        np.save(cache, reused)
        open(_sidecar(cache), "w", encoding="utf-8").write("\n".join(seqs))
        return reused

    import torch
    from transformers import AutoTokenizer, AutoModel

    log.append(f"  loading {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name)
    mdl.eval()

    out = []
    t0 = time.time()
    for i in range(0, len(seqs), batch):
        chunk = seqs[i:i + batch]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  truncation=True, max_length=1024)
        with torch.no_grad():
            h = mdl(**enc).last_hidden_state
        mask = enc["attention_mask"].clone()
        mask[:, 0] = 0                                  # drop BOS
        for j, n in enumerate(enc["attention_mask"].sum(dim=1)):
            mask[j, n - 1] = 0                          # drop EOS
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        out.append(pooled.numpy())
        if (i // batch) % 40 == 0:
            done = min(i + batch, len(seqs))
            rate = done / max(time.time() - t0, 1e-9)
            print(f"    {done}/{len(seqs)}  {rate:.0f} seq/s  "
                  f"~{(len(seqs)-done)/max(rate,1e-9)/60:.1f} min left",
                  flush=True)
    X = np.vstack(out).astype(np.float32)
    dt = time.time() - t0
    log.append(f"  embedded {len(seqs)} peptides in {dt/60:.1f} min "
               f"({dt/len(seqs)*1000:.0f} ms each), dim {X.shape[1]}")
    np.save(cache, X)
    open(_sidecar(cache), "w", encoding="utf-8").write("\n".join(seqs))
    log.append(f"  cached to {cache}")
    return X


def fit_xgb(Xtr, ytr, seed=0):
    from xgboost import XGBClassifier
    spw = max((ytr == 0).sum(), 1) / max((ytr == 1).sum(), 1)
    m = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                      scale_pos_weight=spw, eval_metric="logloss",
                      random_state=seed, n_jobs=0, tree_method="hist")
    m.fit(Xtr, ytr)
    return m


def fit_lr(Xtr, ytr, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=5000, C=1.0,
                                         class_weight="balanced",
                                         random_state=seed))
    m.fit(Xtr, ytr)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=BATCH,
                    help="lower this to 4 or 8 if a big model runs out of RAM")
    ap.add_argument("--tag", default="",
                    help='"" for activity, "tox" for toxicity')
    args = ap.parse_args()
    set_paths(args.tag)

    if not os.path.exists(SPLITS):
        print(f"{SPLITS} not found. Run 05_cluster_split.py first.")
        return 1

    os.makedirs(MODELS, exist_ok=True)
    rows = C.load_splits(SPLITS)
    seqs = [r["sequence"] for r in rows]
    Xp, y = C.physchem_matrix(rows)

    L = []
    L.append(f"peptides: {len(rows)}   active: {int(y.sum())}   "
             f"inactive: {int(len(y)-y.sum())}")
    L.append("")
    L.append("ESM-2 embeddings")
    tag = args.model.split("/")[-1]
    suf = f"_{args.tag}" if args.tag else ""
    Xe = embed_all(seqs, args.model,
                   os.path.join("data", f"esm2{suf}_{tag}.npy"), L, args.batch)

    Xboth = np.hstack([Xe, Xp])
    feature_sets = (("physchem", Xp), ("ESM-2", Xe), ("ESM-2 + physchem", Xboth))

    results = []
    for split_col, split_name in (("split_clustered", "clustered"),
                                  ("split_random", "random")):
        tr = np.array([r[split_col] == "train" for r in rows])
        te = ~tr
        ytr, yte = y[tr], y[te]

        # trivial baseline so the class imbalance stays visible
        p = np.full(len(yte), max(ytr.mean(), 0.5001))
        results.append(("all-positive (trivial)", split_name,
                        C.evaluate(yte, p)))

        # every feature set gets every classifier -- comparing feature sets
        # under one classifier while another classifier is stronger would
        # make the conclusion an artifact of the pairing
        for name, X in feature_sets:
            for clf_name, fit in (("logreg", fit_lr), ("xgboost", fit_xgb)):
                t0 = time.time()
                try:
                    m = fit(X[tr], ytr, args.seed)
                except ImportError:
                    L.append(f"  {clf_name} unavailable -- skipped")
                    continue
                prob = m.predict_proba(X[te])[:, 1]
                results.append((f"{name} + {clf_name}", split_name,
                                C.evaluate(yte, prob)))
                L.append(f"  {name} + {clf_name} on {split_name}: "
                         f"{time.time()-t0:.1f}s")

    L.append(C.results_table(results,
                             f"{HEAD.upper()} MODELS  ({tag})"))

    L.append("")
    L.append("=" * 86)
    L.append("DOES ESM-2 EARN ITS PLACE? (clustered split only)")
    L.append("=" * 86)
    byname = {n: m for n, s, m in results if s == "clustered"}
    # best-vs-best, not logreg-vs-logreg
    best_phys = max((m["roc_auc"] for n, m in byname.items()
                     if n.startswith("physchem")), default=float("nan"))
    best_esm = max((m["roc_auc"] for n, m in byname.items()
                    if n.startswith("ESM-2")), default=float("nan"))
    for n in sorted(byname, key=lambda k: -byname[k]["roc_auc"]):
        L.append(f"  {n:<30}{byname[n]['roc_auc']:.3f}")
    L.append("")
    L.append(f"  best physicochemical : {best_phys:.3f}")
    L.append(f"  best with ESM-2      : {best_esm:.3f}")
    L.append(f"  difference           : {best_esm - best_phys:+.3f}")
    L.append("")
    L.append("  This is BEST-vs-BEST. Comparing ESM-2 under one classifier")
    L.append("  against physicochemical features under a weaker one would")
    L.append("  manufacture a win. A difference under about 0.02 is not a")
    L.append("  result at this sample size -- say so plainly.")

    L.append("")
    L.append("=" * 86)
    L.append("LEAKAGE EFFECT (random ROC-AUC minus clustered ROC-AUC)")
    L.append("=" * 86)
    names = sorted({n for n, s, m in results if n != "all-positive (trivial)"})
    for n in names:
        gap = C.leakage_gap(results, n)
        if not np.isnan(gap):
            L.append(f"  {n:<30}{gap:>+8.3f}")
    L.append("")
    L.append("  Watch whether the gap grows with model capacity: a flexible")
    L.append("  model can memorise families, a linear one largely cannot.")
    L.append("")
    L.append("  Positive = the random split flatters the model. This column")
    L.append("  is the project's headline finding. Report the clustered")
    L.append("  numbers as real performance and this gap as the reason why.")

    # final model on everything, for the app
    L.append("")
    L.append("=" * 86)
    L.append("FINAL MODEL FOR THE APP")
    L.append("=" * 86)
    try:
        final = fit_xgb(Xboth, y, args.seed)
        final_kind = "xgboost"
    except ImportError:
        final = fit_lr(Xboth, y, args.seed)
        final_kind = "logreg"
    path = os.path.join(MODELS, f"{HEAD}_model.pkl")
    with open(path, "wb") as f:
        pickle.dump({"model": final, "esm_model": args.model,
                     "feature_order": "esm2_then_physchem",
                     "esm_dim": int(Xe.shape[1]),
                     "physchem_names": C.FEATURE_NAMES,
                     "classifier": final_kind,
                     "n_train": int(len(y)),
                     "head": HEAD},
                    f)
    L.append(f"  trained on all {len(y)} peptides ({final_kind}) -> {path}")
    L.append("  No test score for this one: nothing is held out. It exists")
    L.append("  to serve predictions, not to be quoted in the report.")

    text = "\n".join(L)
    print(text)
    open(REPORT, "w", encoding="utf-8").write(text)
    print(f"\nWrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
