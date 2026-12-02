r"""
Stage 9: the toxicity head. Labels come from the SAME downloaded records.

No new download. Every DBAASP record already on disk carries a
`hemoliticCytotoxicActivities` list, so the hemolysis data is in data/raw.

THE DATA IS SHAPED DIFFERENTLY FROM THE ACTIVITY DATA. Checked against the
real records, not assumed:
  * `activityMeasureGroup` is null here. The measure lives in
    `activityMeasureForLysisGroup` ("50-60% Hemolysis") and
    `activityMeasureForLysisValue` ("54% Hemolysis").
  * `targetCell` replaces `targetSpecies`, and it is not all erythrocytes:
    the list also holds cancer and fibroblast cell lines (CEM-SS, NIH 3T3,
    HUVEC, HaCat). Cytotoxicity against a cell line is not hemolysis.
  * Units are again split between uM and ug/mL, so conversion by molecular
    weight is required.
  * Each entry is "at concentration C, X% of cells lysed" -- NOT a clean
    HC50. The label rule therefore has to use both numbers together.

THE LABEL RULE, and why this one. There is no single convention in the
literature; published AMP work uses, among others:
  * >20% hemolysis at any concentration = hemolytic, <20% at >=50 uM =
    non-hemolytic  (Capecchi et al.)
  * HC50 <= 128 ug/mL = toxic  (tAMPer, PepGlider)
  * HC50 <= 100 uM = hemolytic
  * <50% hemolysis at 100 ug/mL = non-toxic
The spread between these is itself worth a sentence in the report. We take
a symmetric rule anchored at one concentration, in ug/mL so that it is
directly comparable with the activity head's MIC threshold:

    toxic     : more than 20% hemolysis at 100 ug/mL or below
    non-toxic : 20% hemolysis or less at 100 ug/mL or above
    excluded  : anything that satisfies neither

Both numbers are CONFIG. Change them and rerun for a sensitivity analysis.

Usage:  .venv\Scripts\python.exe 10_build_toxicity.py
Then:   05 / 06 / 07 / 09 with --tag tox
"""

import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amp_common as C

RAW = os.path.join("data", "raw")
OUT = os.path.join("data", "dataset_tox.csv")
REPORT = os.path.join("data", "dataset_tox_report.txt")

# ----------------------------- CONFIG -----------------------------
PCT_THRESHOLD = 20.0       # percent hemolysis separating toxic from not
ANCHOR_UG_ML = 100.0       # the concentration the rule is anchored at
MIN_LEN, MAX_LEN = 5, 60
ERYTHROCYTES_ONLY = True   # False also counts cytotoxicity on cell lines
# ------------------------------------------------------------------

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
WATER = 18.0153


def mol_weight(seq):
    return sum(C.RES_MASS[a] for a in seq) + WATER


def parse_concentration(raw):
    """Return (value, operator). Same messy formats as the MIC field."""
    if raw is None:
        return None, None
    s = str(raw).strip().replace(",", ".")
    if not s or s.upper() in {"NA", "N/A", "ND", "-", "NONE"}:
        return None, None
    op = "="
    for pre, o in (("<=", "<"), (">=", ">"), ("<", "<"), (">", ">")):
        if s.startswith(pre):
            op, s = o, s[len(pre):]
            break
    s = re.split(r"[±]|\+/-|\+-", s)[0].strip()
    nums = re.findall(r"\d+\.?\d*", s)
    if not nums:
        return None, None
    return (float(nums[-1]) if len(nums) > 1 else float(nums[0])), op


def parse_percent(value, group):
    """Return (pct_low, pct_high) from the lysis fields, or (None, None).

    '54% Hemolysis'     -> (54, 54)
    '50-60% Hemolysis'  -> (50, 60)
    '<10% Hemolysis'    -> (0, 10)
    '>90% Hemolysis'    -> (90, 100)
    A band keeps BOTH bounds: a toxic call needs the low bound above the
    threshold, a non-toxic call needs the high bound at or below it. That
    way an ambiguous band is excluded instead of guessed.
    """
    for raw in (value, group):
        if not raw:
            continue
        s = str(raw).strip()
        if not s:
            continue
        if s.startswith("<"):
            n = re.findall(r"\d+\.?\d*", s)
            if n:
                return 0.0, float(n[0])
        if s.startswith(">"):
            n = re.findall(r"\d+\.?\d*", s)
            if n:
                return float(n[0]), 100.0
        n = re.findall(r"\d+\.?\d*", s)
        if len(n) >= 2:
            lo, hi = float(n[0]), float(n[1])
            return min(lo, hi), max(lo, hi)
        if len(n) == 1:
            return float(n[0]), float(n[0])
    return None, None


def to_ug_ml(value, unit_name, seq):
    if value is None:
        return None
    u = (unit_name or "").lower().replace("µ", "u").replace("μ", "u")
    u = u.replace(" ", "")
    if "ug/ml" in u or "mcg/ml" in u or "mg/l" in u:
        return value
    if u.startswith("um") or "umol" in u:
        return value * mol_weight(seq) / 1000.0
    if u.startswith("nm"):
        return value * mol_weight(seq) / 1e6
    if u.startswith("mm"):
        return value * mol_weight(seq)
    if u.startswith("ng/ml"):
        return value / 1000.0
    if u.startswith("mg/ml"):
        return value * 1000.0
    return None


def is_erythrocyte(cell):
    return "erythrocyte" in (cell or "").lower() or "rbc" in (cell or "").lower()


def main():
    if not os.path.isdir(RAW) or not os.listdir(RAW):
        print(f"No cached records in {RAW}. Run 03_download_dbaasp.py first.")
        return 1

    files = [f for f in os.listdir(RAW) if f.endswith(".json")]
    print(f"Parsing {len(files)} cached records for hemolysis data...\n")

    rows, drops = [], Counter()
    cells_seen, units_seen, groups_seen = Counter(), Counter(), Counter()
    unparsed_pct, unparsed_conc = Counter(), Counter()
    n_with_block = 0
    hc50_alt = Counter()

    for fn in files:
        try:
            rec = json.load(open(os.path.join(RAW, fn), encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            drops["unreadable json"] += 1
            continue

        seq = (rec.get("sequence") or "").strip().upper()
        if not seq:
            drops["no sequence"] += 1
            continue
        if set(seq) - STANDARD:
            drops["non-standard amino acids"] += 1
            continue
        if not (MIN_LEN <= len(seq) <= MAX_LEN):
            drops[f"length outside {MIN_LEN}-{MAX_LEN}"] += 1
            continue
        comp = rec.get("complexity") or {}
        cname = (comp.get("name") if isinstance(comp, dict) else str(comp)) \
            or "Monomer"
        if cname.strip().lower() != "monomer":
            drops["not a monomer"] += 1
            continue

        block = rec.get("hemoliticCytotoxicActivities") or []
        if not block:
            drops["no hemolysis/cytotoxicity data"] += 1
            continue
        n_with_block += 1

        obs = []
        for a in block:
            cell = (a.get("targetCell") or {}).get("name") or ""
            cells_seen[cell or "(none)"] += 1
            if ERYTHROCYTES_ONLY and not is_erythrocyte(cell):
                continue

            grp = (a.get("activityMeasureForLysisGroup") or {}).get("name")
            groups_seen[grp or "(none)"] += 1
            plo, phi = parse_percent(a.get("activityMeasureForLysisValue"), grp)
            if plo is None:
                unparsed_pct[f"{a.get('activityMeasureForLysisValue')!r} / "
                             f"{grp!r}"] += 1
                continue

            unit = (a.get("unit") or {}).get("name")
            units_seen[unit] += 1
            val, op = parse_concentration(a.get("concentration"))
            ug = to_ug_ml(val, unit, seq)
            if ug is None:
                unparsed_conc[f"{a.get('concentration')!r} [{unit}]"] += 1
                continue
            obs.append((ug, op, plo, phi))
            # alternative rule, reported for sensitivity only
            if 40.0 <= plo <= 60.0 or 40.0 <= phi <= 60.0:
                hc50_alt["toxic (HC50 <= 128)" if ug <= 128.0
                         else "non-toxic (HC50 > 128)"] += 1

        if not obs:
            drops["no usable erythrocyte measurement"] += 1
            continue

        # toxic: clearly above the percent threshold, at or below the anchor
        toxic = any(plo > PCT_THRESHOLD and op != ">" and ug <= ANCHOR_UG_ML
                    for ug, op, plo, phi in obs)
        # non-toxic: never above the threshold, and tested at or above anchor
        gentle_everywhere = all(phi <= PCT_THRESHOLD
                                for ug, op, plo, phi in obs)
        tested_high = any(ug >= ANCHOR_UG_ML for ug, op, plo, phi in obs)

        if toxic:
            label = 1
        elif gentle_everywhere and tested_high:
            label = 0
        else:
            drops["ambiguous (neither rule satisfied)"] += 1
            continue

        worst = max(plo for _, _, plo, _ in obs)
        lowest = min(ug for ug, _, _, _ in obs)
        rows.append({
            "id": rec.get("id"), "sequence": seq, "length": len(seq),
            "label": label,
            "max_hemolysis_pct": round(worst, 1),
            "min_tested_ug_ml": round(lowest, 2),
            "net_charge": round(C.physchem(seq)[2], 1),
            "n_measurements": len(obs),
        })

    by_seq = {}
    for r in sorted(rows, key=lambda r: -r["max_hemolysis_pct"]):
        by_seq.setdefault(r["sequence"], r)
    dedup = list(by_seq.values())
    drops["duplicate sequence"] = len(rows) - len(dedup)

    os.makedirs("data", exist_ok=True)
    cols = ["id", "sequence", "length", "label", "max_hemolysis_pct",
            "min_tested_ug_ml", "net_charge", "n_measurements"]
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(cols) + "\n")
        for r in dedup:
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    pos = sum(r["label"] for r in dedup)
    neg = len(dedup) - pos
    L = []
    L.append("DBAASP toxicity dataset build report")
    L.append("=" * 62)
    L.append(f"rule: toxic = more than {PCT_THRESHOLD:g}% hemolysis at "
             f"{ANCHOR_UG_ML:g} ug/mL or below")
    L.append(f"      non-toxic = at most {PCT_THRESHOLD:g}% hemolysis, "
             f"tested at {ANCHOR_UG_ML:g} ug/mL or above")
    L.append(f"target cells: {'erythrocytes only' if ERYTHROCYTES_ONLY else 'erythrocytes and cell lines'}")
    L.append("")
    L.append(f"records parsed          : {len(files)}")
    L.append(f"with a hemolysis block  : {n_with_block}")
    L.append(f"kept                    : {len(dedup)}")
    L.append(f"  toxic                 : {pos}")
    L.append(f"  non-toxic             : {neg}")
    if neg:
        L.append(f"  ratio                 : {pos/neg:.2f} : 1")
    L.append("")
    L.append("dropped:")
    for k, v in drops.most_common():
        if v:
            L.append(f"  {k:<42}{v:>7}")
    L.append("")
    L.append("target cells encountered:")
    for k, v in cells_seen.most_common(14):
        mark = "*" if is_erythrocyte(k) else " "
        L.append(f"  {mark} {k:<44}{v:>7}")
    L.append("  (* counted; the rest are cytotoxicity, not hemolysis)")
    L.append("")
    L.append("lysis measure groups encountered:")
    for k, v in groups_seen.most_common(14):
        L.append(f"  {k:<46}{v:>7}")
    L.append("")
    L.append("units encountered:")
    for k, v in units_seen.most_common(8):
        L.append(f"  {str(k):<46}{v:>7}")
    if unparsed_pct:
        L.append("")
        L.append("hemolysis percentages that could not be parsed:")
        for k, v in unparsed_pct.most_common(10):
            L.append(f"  {k:<46}{v:>7}")
    if unparsed_conc:
        L.append("")
        L.append("concentrations that could not be parsed:")
        for k, v in unparsed_conc.most_common(10):
            L.append(f"  {k:<46}{v:>7}")
    if hc50_alt:
        L.append("")
        L.append("sensitivity check, alternative HC50 <= 128 ug/mL rule:")
        for k, v in hc50_alt.most_common():
            L.append(f"  {k:<46}{v:>7}")
        L.append("  (measurement counts near the 50% band, not peptide counts)")

    if dedup:
        tox_l = [r["length"] for r in dedup if r["label"] == 1]
        non_l = [r["length"] for r in dedup if r["label"] == 0]
        tox_q = [r["net_charge"] for r in dedup if r["label"] == 1]
        non_q = [r["net_charge"] for r in dedup if r["label"] == 0]
        L.append("")
        if tox_l and non_l:
            L.append(f"mean length  toxic {sum(tox_l)/len(tox_l):.1f}  "
                     f"non-toxic {sum(non_l)/len(non_l):.1f}")
            L.append(f"mean charge  toxic {sum(tox_q)/len(tox_q):+.1f}  "
                     f"non-toxic {sum(non_q)/len(non_q):+.1f}")

    L.append("")
    L.append("=" * 62)
    if len(dedup) < 400:
        L.append("WARNING: this dataset is small. A clustered split will")
        L.append("leave very few peptides per class in the test set, so the")
        L.append("confidence intervals will be wide. Report them, and say")
        L.append("plainly that the toxicity head is less certain than the")
        L.append("activity head rather than quoting a bare number.")
    else:
        L.append("Next: 05_cluster_split.py --tag tox, then 06 / 07 --tag tox")

    text = "\n".join(L)
    print(text)
    open(REPORT, "w", encoding="utf-8").write(text)
    print(f"\nWrote {OUT} and {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
