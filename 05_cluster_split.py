r"""
Stage 4: cluster by sequence similarity, then split BY CLUSTER.

This is the scientific core of the project.

WHY: antimicrobial peptides come in families. Magainin-1 and Magainin-2 differ
by a few residues. Split randomly and one lands in train, the other in test --
the model recognises a near-duplicate, scores brilliantly, and has learned
nothing that generalises. That is data leakage, and it is why published AMP
predictors often report numbers that collapse on genuinely novel peptides.

WHAT THIS DOES: MMseqs2 groups sequences at >= 40% identity into clusters.
We then assign WHOLE CLUSTERS to train or test, so no test peptide has a
close relative in training. We ALSO build a random split of identical size,
so you can report both and quantify the inflation.

THE HEADLINE NUMBER: this script measures, exactly, what fraction of test
peptides in the random split share a cluster with a training peptide. In the
clustered split that figure is 0 by construction. The difference in model
performance between the two splits is your project's main finding.

Usage:
  .venv\Scripts\python.exe 05_cluster_split.py
  .venv\Scripts\python.exe 05_cluster_split.py --min-seq-id 0.3 --test-frac 0.2
"""

import argparse
import csv
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict

# paths are set from --tag so the same code serves the activity and the
# toxicity datasets. No tag = the activity head.
DATASET = FASTA = CLUSTER_DIR = SPLITS = REPORT = None


POS = NEG = None


def set_paths(tag):
    global DATASET, FASTA, CLUSTER_DIR, SPLITS, REPORT, POS, NEG
    POS, NEG = ("toxic", "non-toxic") if tag == "tox" else ("active", "inactive")
    suf = f"_{tag}" if tag else ""
    DATASET = os.path.join("data", f"dataset{suf}.csv")
    FASTA = os.path.join("data", f"peptides{suf}.fasta")
    CLUSTER_DIR = os.path.join("data", f"mmseqs{suf}")
    SPLITS = os.path.join("data", f"splits{suf}.csv")
    REPORT = os.path.join("data", f"split_report{suf}.txt")


set_paths("")

DEFAULT_MMSEQS = r"C:\Users\mag2m\Desktop\mmseqs\mmseqs.bat"


def section(t, out):
    out.append("")
    out.append("=" * 62)
    out.append(t)
    out.append("=" * 62)


def load_dataset():
    rows = []
    with open(DATASET, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"id": r["id"], "sequence": r["sequence"],
                         "label": int(r["label"]), "length": int(r["length"]),
                         "net_charge": float(r.get("net_charge", 0.0))})
    return rows


def write_fasta(rows):
    os.makedirs("data", exist_ok=True)
    with open(FASTA, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(f">{r['id']}\n{r['sequence']}\n")
    return FASTA


def run_mmseqs(mmseqs, min_seq_id, coverage, sensitivity, log):
    """Run easy-cluster. Returns the path to the *_cluster.tsv file."""
    os.makedirs(CLUSTER_DIR, exist_ok=True)
    prefix = os.path.join(CLUSTER_DIR, "clu")
    tmp = os.path.join(CLUSTER_DIR, "tmp")
    cmd = [mmseqs, "easy-cluster", FASTA, prefix, tmp,
           "--min-seq-id", str(min_seq_id),
           "-c", str(coverage),
           "--cov-mode", "1",
           "-s", str(sensitivity),
           "-k", "5",                    # short peptides need a small k-mer
           "--alignment-mode", "3",
           "--max-seqs", "1000"]
    log.append("command:")
    log.append("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    except FileNotFoundError:
        log.append(f"\nERROR: could not find MMseqs2 at:\n  {mmseqs}")
        log.append("Pass the right path with --mmseqs, pointing at mmseqs.bat")
        return None
    except subprocess.TimeoutExpired:
        log.append("\nERROR: MMseqs2 timed out after 60 minutes.")
        return None

    tail = (p.stdout or "").strip().splitlines()[-15:]
    log.append("")
    log.append("mmseqs output (last lines):")
    log.extend("  " + l for l in tail)
    if p.returncode != 0:
        log.append(f"\nERROR: mmseqs exited with code {p.returncode}")
        for l in (p.stderr or "").strip().splitlines()[-15:]:
            log.append("  " + l)
        log.append("\nIf the error mentions bash/busybox, run mmseqs.bat once")
        log.append("manually first -- it installs helper tools on first use.")
        return None

    tsv = prefix + "_cluster.tsv"
    return tsv if os.path.exists(tsv) else None


def read_clusters(tsv):
    """_cluster.tsv is: representative_id <tab> member_id, one pair per line."""
    member_to_rep = {}
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                member_to_rep[parts[1]] = parts[0]
    return member_to_rep


def split_by_cluster(rows, member_to_rep, test_frac, seed):
    """Assign whole clusters to train/test, keeping the label ratio similar.

    Greedy: biggest clusters first, each goes to whichever side is currently
    furthest below its quota. Big clusters placed first means the small ones
    can fine-tune the balance afterwards.
    """
    rnd = random.Random(seed)
    clusters = defaultdict(list)
    for r in rows:
        clusters[member_to_rep.get(r["id"], f"__singleton_{r['id']}")].append(r)

    order = sorted(clusters.values(), key=lambda c: (-len(c), c[0]["id"]))
    target_test = test_frac * len(rows)
    test, train = [], []
    t_pos = t_neg = r_pos = r_neg = 0

    for members in order:
        pos = sum(m["label"] for m in members)
        neg = len(members) - pos
        # how badly does each side need these?
        need_test = (target_test - len(test)) / max(target_test, 1)
        need_train = ((len(rows) - target_test) - len(train)) / \
                     max(len(rows) - target_test, 1)
        if need_test > need_train:
            test.extend(members); t_pos += pos; t_neg += neg
        else:
            train.extend(members); r_pos += pos; r_neg += neg

    rnd.shuffle(train); rnd.shuffle(test)
    return train, test, clusters


def random_split(rows, test_frac, seed):
    rnd = random.Random(seed + 1)
    shuffled = rows[:]
    rnd.shuffle(shuffled)
    n_test = int(round(test_frac * len(rows)))
    return shuffled[n_test:], shuffled[:n_test]


def leakage(train, test, member_to_rep):
    """Fraction of test peptides whose cluster also appears in train."""
    def rep(r):
        return member_to_rep.get(r["id"], f"__singleton_{r['id']}")
    train_reps = {rep(r) for r in train}
    hit = sum(1 for r in test if rep(r) in train_reps)
    return hit, len(test)


def describe(name, train, test, member_to_rep, out):
    tp = sum(r["label"] for r in train)
    sp = sum(r["label"] for r in test)
    hit, n = leakage(train, test, member_to_rep)
    out.append(f"  {name}")
    out.append(f"    train {len(train):>6}  {POS} {tp:>5}  "
               f"{NEG} {len(train)-tp:>5}")
    out.append(f"    test  {len(test):>6}  {POS} {sp:>5}  "
               f"{NEG} {len(test)-sp:>5}")
    if test:
        out.append(f"    test peptides with a >=ID-threshold relative in "
                   f"train: {hit}/{n} ({100*hit/n:.1f}%)")
    return hit, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmseqs", default=DEFAULT_MMSEQS)
    ap.add_argument("--min-seq-id", type=float, default=0.4)
    ap.add_argument("--coverage", type=float, default=0.8)
    ap.add_argument("--sensitivity", type=float, default=7.5)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="",
                    help='dataset to use: "" for activity, "tox" for toxicity')
    args = ap.parse_args()
    set_paths(args.tag)

    out = []

    if not os.path.exists(DATASET):
        print(f"{DATASET} not found. Run 04_build_dataset.py first.")
        return 1

    rows = load_dataset()
    section("1. Dataset", out)
    pos = sum(r["label"] for r in rows)
    out.append(f"  peptides : {len(rows)}")
    out.append(f"  {POS:<9}: {pos}")
    out.append(f"  {NEG:<9}: {len(rows)-pos}")
    if len(rows) < 50:
        out.append("  NOTE: very small. Is the download still running?")

    write_fasta(rows)
    out.append(f"  wrote {FASTA}")

    section(f"2. MMseqs2 clustering at {args.min_seq_id:.0%} identity", out)
    tsv = run_mmseqs(args.mmseqs, args.min_seq_id, args.coverage,
                     args.sensitivity, out)
    if tsv is None:
        print("\n".join(out))
        open(REPORT, "w", encoding="utf-8").write("\n".join(out))
        return 1

    member_to_rep = read_clusters(tsv)
    sizes = Counter(member_to_rep.values())
    n_clust = len(sizes)
    singletons = sum(1 for v in sizes.values() if v == 1)
    out.append("")
    out.append(f"  sequences clustered : {len(member_to_rep)}")
    out.append(f"  clusters            : {n_clust}")
    out.append(f"  singletons          : {singletons} "
               f"({100*singletons/max(n_clust,1):.0f}% of clusters)")
    out.append(f"  largest cluster     : {max(sizes.values()) if sizes else 0}")
    top = ", ".join(str(s) for _, s in sizes.most_common(8))
    out.append(f"  biggest cluster sizes: {top}")
    if n_clust and singletons / n_clust > 0.95:
        out.append("")
        out.append("  WARNING: almost everything is a singleton. For short")
        out.append("  peptides try --min-seq-id 0.3 --coverage 0.5, or raise")
        out.append("  --sensitivity. Clustering that finds no families cannot")
        out.append("  prevent leakage.")

    section("3. Splits", out)
    tr_c, te_c, _ = split_by_cluster(rows, member_to_rep,
                                     args.test_frac, args.seed)
    tr_r, te_r = random_split(rows, args.test_frac, args.seed)
    hit_c, n_c = describe("CLUSTERED split (use this one)", tr_c, te_c,
                          member_to_rep, out)
    out.append("")
    hit_r, n_r = describe("RANDOM split (for comparison only)", tr_r, te_r,
                          member_to_rep, out)

    section("4. The leakage your project is about", out)
    pc = 100*hit_c/max(n_c, 1)
    pr = 100*hit_r/max(n_r, 1)
    out.append(f"  random split   : {pr:.1f}% of test peptides have a close")
    out.append(f"                   relative sitting in the training set")
    out.append(f"  clustered split: {pc:.1f}%")
    out.append("")
    out.append("  Every one of those is a peptide the model can get right by")
    out.append("  recognition rather than by generalisation. Train on both")
    out.append("  splits and report both scores: the gap is your result.")

    # write splits
    rep_of = {r["id"]: member_to_rep.get(r["id"], f"__singleton_{r['id']}")
              for r in rows}
    in_test_c = {r["id"] for r in te_c}
    in_test_r = {r["id"] for r in te_r}
    cols = ["id", "sequence", "label", "length", "net_charge",
            "cluster", "split_clustered", "split_random"]
    with open(SPLITS, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r["id"], r["sequence"], r["label"], r["length"],
                        r["net_charge"], rep_of[r["id"]],
                        "test" if r["id"] in in_test_c else "train",
                        "test" if r["id"] in in_test_r else "train"])
    out.append("")
    out.append(f"Wrote {SPLITS}")

    text = "\n".join(out)
    print(text)
    open(REPORT, "w", encoding="utf-8").write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
