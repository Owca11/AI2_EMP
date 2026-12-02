r"""Shared pieces: physicochemical features and the evaluation table.

Imported by 06_features_baseline.py and 07_esm_model.py so that the
physicochemical and ESM-2 results are produced by identical code and are
therefore actually comparable.
"""

import csv
import math

import numpy as np

# Kyte-Doolittle hydropathy
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
      "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
      "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
      "Y": -1.3, "V": 4.2}
# Eisenberg consensus, used for the hydrophobic moment
EISEN = {"A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
         "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
         "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
         "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08}
AA = "ACDEFGHIKLMNPQRSTVWY"
RES_MASS = {"A": 71.0788, "C": 103.1388, "D": 115.0886, "E": 129.1155,
            "F": 147.1766, "G": 57.0519, "H": 137.1411, "I": 113.1594,
            "K": 128.1741, "L": 113.1594, "M": 131.1926, "N": 114.1038,
            "P": 97.1167, "Q": 128.1307, "R": 156.1875, "S": 87.0782,
            "T": 101.1051, "V": 99.1326, "W": 186.2132, "Y": 163.1760}

FEATURE_NAMES = (
    ["length", "mol_weight", "net_charge", "charge_density", "gravy",
     "hydrophobic_moment", "hydrophobic_fraction", "aromaticity",
     "aliphatic_index", "boman", "frac_cationic", "frac_anionic"]
    + [f"frac_{a}" for a in AA]
)


def hydrophobic_moment(seq, angle=100.0):
    """Amphipathicity: how well hydrophobic residues segregate on one face
    of an alpha helix. High values are characteristic of membrane-active
    peptides, which is most antimicrobial peptides."""
    rad = math.radians(angle)
    sx = sum(EISEN.get(a, 0.0) * math.cos(i * rad) for i, a in enumerate(seq))
    sy = sum(EISEN.get(a, 0.0) * math.sin(i * rad) for i, a in enumerate(seq))
    return math.sqrt(sx * sx + sy * sy) / max(len(seq), 1)


def physchem(seq):
    n = max(len(seq), 1)
    pos = seq.count("K") + seq.count("R")
    his = seq.count("H")
    negc = seq.count("D") + seq.count("E")
    charge = pos + 0.1 * his - negc
    gravy = sum(KD.get(a, 0.0) for a in seq) / n
    hydro = sum(1 for a in seq if a in "AILMFVWC") / n
    arom = sum(1 for a in seq if a in "FWY") / n
    aliph = (100.0 * (seq.count("A") + 2.9 * seq.count("V")
             + 3.9 * (seq.count("I") + seq.count("L"))) / n)
    # Boman index: potential to bind other proteins
    boman = -sum(EISEN.get(a, 0.0) for a in seq) / n
    f = [n, sum(RES_MASS.get(a, 0.0) for a in seq) + 18.0153, charge,
         charge / n, gravy, hydrophobic_moment(seq), hydro, arom, aliph,
         boman, pos / n, negc / n]
    f += [seq.count(a) / n for a in AA]
    return f


def load_splits(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def physchem_matrix(rows):
    X = np.array([physchem(r["sequence"]) for r in rows], dtype=np.float64)
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    return X, y


def evaluate(y_true, prob):
    """ROC-AUC, PR-AUC, F1, recall, precision, Brier. Matches the metrics
    named in the Lean Canvas."""
    from sklearn.metrics import (average_precision_score, brier_score_loss,
                                 f1_score, precision_score, recall_score,
                                 roc_auc_score)
    pred = (prob >= 0.5).astype(int)
    out = {}
    uniq = set(y_true.tolist())
    out["n"] = len(y_true)
    out["n_pos"] = int(y_true.sum())
    out["n_neg"] = int(len(y_true) - y_true.sum())
    if len(uniq) < 2:
        out["roc_auc"] = out["pr_auc"] = float("nan")
    else:
        out["roc_auc"] = roc_auc_score(y_true, prob)
        out["pr_auc"] = average_precision_score(y_true, prob)
    out["f1"] = f1_score(y_true, pred, zero_division=0)
    out["recall"] = recall_score(y_true, pred, zero_division=0)
    out["precision"] = precision_score(y_true, pred, zero_division=0)
    # recall on the INACTIVE class: can the model spot a weak peptide?
    neg = (y_true == 0)
    out["specificity"] = (float((pred[neg] == 0).mean())
                          if neg.any() else float("nan"))
    out["brier"] = brier_score_loss(y_true, prob)
    return out


def results_table(results, title):
    """results: list of (model_name, split_name, metrics dict)."""
    L = []
    L.append("")
    L.append("=" * 88)
    L.append(title)
    L.append("=" * 88)
    L.append(f"{'model':<28}{'split':<11}{'ROC-AUC':>9}{'spec':>7}"
             f"{'recall':>8}{'F1':>7}{'Brier':>8}{'test n':>8}")
    L.append("-" * 88)
    for name, split, m in results:
        L.append(f"{name:<28}{split:<11}{m['roc_auc']:>9.3f}"
                 f"{m['specificity']:>7.3f}{m['recall']:>8.3f}"
                 f"{m['f1']:>7.3f}{m['brier']:>8.3f}{m['n']:>8}")
    L.append("")
    L.append("spec = recall on the INACTIVE class (does it spot weak "
             "peptides?)")
    return "\n".join(L)


def leakage_gap(results, model_name):
    """The project's headline number: how much the random split inflates
    the score for one model."""
    by = {s: m for n, s, m in results if n == model_name}
    if "clustered" in by and "random" in by:
        return by["random"]["roc_auc"] - by["clustered"]["roc_auc"]
    return float("nan")
