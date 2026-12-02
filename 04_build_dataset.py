r"""
Stage 3: turn cached DBAASP records into a labelled dataset.

THE LABEL DEFINITION LIVES HERE. Read this before you defend the project.

MIC = Minimum Inhibitory Concentration: the lowest peptide concentration that
visibly stops bacteria growing. LOWER MIC = MORE POTENT.

DBAASP stores a continuous MIC per peptide per target organism; your model
outputs a binary probability, so the values must be binarised:

    active   : MIC <= 32 ug/mL   against at least one bacterial target
    inactive : MIC >= 128 ug/mL  against every measured bacterial target
    excluded : everything between (the "gray zone")

Dropping the gray zone costs data but cuts label noise: a peptide at 64 ug/mL
is neither convincingly active nor convincingly inactive. Both thresholds are
CONFIG below -- change them and rerun for a sensitivity analysis.

Four things this script must get right, all learned from the real records:

 1. MEASURE TYPE. Only about three quarters of DBAASP's activity entries are
    MIC. The rest are MBC, IC50, LC50, ED50, EC50, cytotoxicity. An IC50
    against a human cell line is not antibacterial potency, so we keep MIC
    only (MIC50 optionally, see CONFIG).

 2. TARGET ORGANISM. DBAASP includes Candida, Aspergillus, Cryptococcus
    (fungi), Leishmania (parasite), HIV (virus) and human cell lines. Only
    bacterial targets count toward an antibacterial label.

 3. UNITS. Roughly half the entries are ug/mL and half uM. uM must be
    converted using each peptide's molecular weight, or your threshold means
    different things for different peptides.

 4. CONCENTRATION FORMAT. Real values include '>64', '8-16', '32.0+/-0.0',
    '2.92-46.73', 'NA' and trailing spaces. A range keeps its UPPER bound
    (so ambiguous ranges fall into the gray zone rather than being called
    active). A '+/-' keeps the CENTRAL value, not the error term.

Usage:  .venv\Scripts\python.exe 04_build_dataset.py
"""

import json
import os
import re
import sys
from collections import Counter

RAW = os.path.join("data", "raw")
OUT = os.path.join("data", "dataset.csv")
REPORT = os.path.join("data", "dataset_report.txt")

# ----------------------------- CONFIG -----------------------------
ACTIVE_MAX = 32.0        # ug/mL
INACTIVE_MIN = 128.0     # ug/mL
MIN_LEN, MAX_LEN = 5, 60
KEEP_MEASURES = {"MIC"}  # add "MIC50" to be more inclusive
RESTRICT_GROUPS = None   # None = any bacteria. Or {"Gram-"} / {"Gram+"}
# ------------------------------------------------------------------

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")

# Bacterial genera seen in DBAASP. Anything not here is reported, not silently
# dropped -- check the report's "unrecognised genera" list and extend this.
BACTERIAL_GENERA = {
    "staphylococcus", "pseudomonas", "escherichia", "enterococcus",
    "acinetobacter", "streptococcus", "bacillus", "salmonella", "lactococcus",
    "klebsiella", "listeria", "micrococcus", "xanthomonas", "proteus",
    "serratia", "mycobacterium", "stenotrophomonas", "enterobacter",
    "kocuria", "shigella", "vibrio", "helicobacter", "campylobacter",
    "clostridium", "corynebacterium", "lactobacillus", "neisseria",
    "haemophilus", "burkholderia", "yersinia", "legionella", "streptomyces",
    "bacteroides", "porphyromonas", "prevotella", "fusobacterium",
    "actinomyces", "propionibacterium", "cutibacterium", "brevibacterium",
    "agrobacterium", "erwinia", "ralstonia", "aeromonas", "bordetella",
    "brucella", "francisella", "moraxella", "morganella", "providencia",
    "citrobacter", "pantoea", "paenibacillus", "geobacillus", "nocardia",
    "rhodococcus", "gardnerella", "treponema", "borrelia", "leptospira",
    "chlamydia", "mycoplasma", "ureaplasma", "rickettsia", "coxiella",
    "bifidobacterium", "leuconostoc", "pediococcus", "weissella",
    "carnobacterium", "aerococcus", "gemella", "rothia", "arthrobacter",
    "sarcina", "deinococcus", "thermus", "synechocystis", "anabaena",
    "flavobacterium", "sphingomonas", "alcaligenes", "achromobacter",
    "cronobacter", "edwardsiella", "photobacterium", "plesiomonas",
    "shewanella", "sinorhizobium", "rhizobium", "azotobacter", "methicillin",
    "aggregatibacter", "franconibacter", "kluyvera", "raoultella",
    "mannheimia", "akkermansia", "collinsella", "parabacteroides",
    "odoribacter", "alistipes", "roseburia", "faecalibacterium",
    "veillonella", "pasteurella", "peptostreptococcus", "peptoniphilus",
    "finegoldia", "anaerococcus", "parvimonas", "eggerthella", "atopobium",
    "elizabethkingia", "chryseobacterium", "delftia", "comamonas",
}

RES_MASS = {
    "A": 71.0788, "C": 103.1388, "D": 115.0886, "E": 129.1155, "F": 147.1766,
    "G": 57.0519, "H": 137.1411, "I": 113.1594, "K": 128.1741, "L": 113.1594,
    "M": 131.1926, "N": 114.1038, "P": 97.1167, "Q": 128.1307, "R": 156.1875,
    "S": 87.0782, "T": 101.1051, "V": 99.1326, "W": 186.2132, "Y": 163.1760,
}
WATER = 18.0153


def mol_weight(seq):
    return sum(RES_MASS[a] for a in seq) + WATER


def net_charge(seq):
    return (seq.count("K") + seq.count("R") + 0.1 * seq.count("H")
            - seq.count("D") - seq.count("E"))


def parse_concentration(raw):
    """Return (value, operator) from a DBAASP concentration string.

    '16'          -> (16.0, '=')
    '>64'         -> (64.0, '>')     cannot support an 'active' call
    '8-16'        -> (16.0, '=')     range keeps its UPPER bound
    '32.0+/-0.0'  -> (32.0, '=')     keeps the central value, drops the error
    'NA'          -> (None, None)
    """
    if raw is None:
        return None, None
    s = str(raw).strip().replace(",", ".")
    if not s or s.upper() in {"NA", "N/A", "ND", "-", "NONE"}:
        return None, None

    op = "="
    for prefix, o in (("<=", "<"), (">=", ">"), ("<", "<"), (">", ">")):
        if s.startswith(prefix):
            op, s = o, s[len(prefix):]
            break

    # a +/- error term: keep only what comes before it
    s = re.split(r"[±]|\+/-|\+-", s)[0].strip()

    nums = re.findall(r"\d+\.?\d*", s)
    if not nums:
        return None, None
    # a range keeps its upper bound; a single value is itself
    return float(nums[-1]) if len(nums) > 1 else float(nums[0]), op


def to_ug_ml(value, unit_name, seq):
    """Convert to ug/mL, or None if the unit is unusable."""
    if value is None:
        return None
    u = (unit_name or "").lower().replace("µ", "u").replace("μ", "u")
    u = u.replace(" ", "")
    if "ug/ml" in u or "mcg/ml" in u or "mg/l" in u:
        return value
    if u.startswith("um") or "umol" in u or "micromol" in u:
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


# Genus endings that are bacterial by nomenclature convention. These catch the
# long tail across 25,000 records without hand-listing every genus -- notably
# the ex-Lactobacillus split (Lacticaseibacillus, Lactiplantibacillus,
# Latilactobacillus, Limosilactobacillus, ...), which is dozens of genera.
# NOTE: "-coccus" is deliberately NOT here. Cryptococcus is a fungus.
BACTERIAL_SUFFIXES = (
    "bacillus", "bacter", "bacterium", "monas", "plasma", "vibrio",
    "spirillum", "spira", "nema", "philus", "cella",
)

# Explicit non-bacteria (fungi, parasites, viruses, host cells). Belt and
# braces: these should not match the suffixes above, but if DBAASP adds an
# odd name we fail closed rather than silently calling a fungus a bacterium.
NON_BACTERIAL = {
    "candida", "aspergillus", "saccharomyces", "cryptococcus", "fusarium",
    "botrytis", "penicillium", "trichosporon", "rhizopus", "alternaria",
    "neurospora", "pichia", "trichoderma", "ascochyta", "trichophyton",
    "geotrichum", "batrachochytrium", "pyricularia", "malassezia",
    "microsporum", "epidermophyton", "mucor", "colletotrichum",
    "magnaporthe", "verticillium", "sclerotinia", "rhodotorula",
    "debaryomyces", "kluyveromyces", "yarrowia", "zygosaccharomyces",
    "leishmania", "plasmodium", "trypanosoma", "toxoplasma", "giardia",
    "entamoeba", "acanthamoeba", "trichomonas", "schistosoma",
    "human", "mouse", "mice", "rat", "rabbit", "sheep", "bovine", "horse",
    "hiv", "hiv-1", "hsv", "influenza", "hepatitis", "vero", "hela",
}


def is_bacterial(species):
    """Is this target a bacterium? Unrecognised names are reported, not kept."""
    if not species:
        return False
    first = species.strip().split()[0].lower().strip("[](),.")
    if first in NON_BACTERIAL:
        return False
    if first in BACTERIAL_GENERA:
        return True
    return first.endswith(BACTERIAL_SUFFIXES)


def main():
    if not os.path.isdir(RAW) or not os.listdir(RAW):
        print(f"No cached records in {RAW}. Run 03_download_dbaasp.py first.")
        return 1

    files = [f for f in os.listdir(RAW) if f.endswith(".json")]
    print(f"Parsing {len(files)} cached records...\n")

    rows, drops = [], Counter()
    measures_seen, units_seen = Counter(), Counter()
    unknown_genera, unusable_conc = Counter(), Counter()

    for fn in files:
        path = os.path.join(RAW, fn)
        try:
            rec = json.load(open(path, encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            drops["unreadable json"] += 1
            continue

        seq = (rec.get("sequence") or "").strip().upper()
        if not seq:
            drops["no sequence (multimer/multi-peptide)"] += 1
            continue
        if set(seq) - STANDARD:
            drops["non-standard amino acids"] += 1
            continue
        if not (MIN_LEN <= len(seq) <= MAX_LEN):
            drops[f"length outside {MIN_LEN}-{MAX_LEN}"] += 1
            continue

        # complexity is an object: {"name": "Monomer"}
        complexity = (rec.get("complexity") or {})
        cname = (complexity.get("name") if isinstance(complexity, dict)
                 else str(complexity)) or "Monomer"
        if cname.strip().lower() != "monomer":
            drops[f"not a monomer ({cname})"] += 1
            continue

        groups = {(g or {}).get("name") for g in (rec.get("targetGroups") or [])}
        groups.discard(None)
        if RESTRICT_GROUPS and not (groups & RESTRICT_GROUPS):
            drops["target group out of scope"] += 1
            continue

        mics = []
        for ta in (rec.get("targetActivities") or []):
            measure = ((ta.get("activityMeasureGroup") or {}).get("name")
                       or ta.get("activityMeasureValue") or "unknown")
            measures_seen[measure] += 1
            if measure not in KEEP_MEASURES:
                continue

            species = (ta.get("targetSpecies") or {}).get("name") or ""
            if not is_bacterial(species):
                first = species.split()[0] if species.split() else "?"
                unknown_genera[first] += 1
                continue

            unit = (ta.get("unit") or {}).get("name")
            units_seen[unit] += 1
            val, op = parse_concentration(ta.get("concentration"))
            ug = to_ug_ml(val, unit, seq)
            if ug is None:
                unusable_conc[f"{ta.get('concentration')!r} [{unit}]"] += 1
                continue
            mics.append((ug, op, species))

        if not mics:
            drops["no usable bacterial MIC"] += 1
            continue

        # '>X' means "not inhibited at X" -- it cannot support an active call
        active = any(op != ">" and m <= ACTIVE_MAX for m, op, _ in mics)
        inactive = all(m >= INACTIVE_MIN or (op == ">" and m >= ACTIVE_MAX)
                       for m, op, _ in mics)

        if active:
            label = 1
        elif inactive:
            label = 0
        else:
            drops["gray zone"] += 1
            continue

        rows.append({
            "id": rec.get("id"),
            "sequence": seq,
            "length": len(seq),
            "label": label,
            "min_mic_ug_ml": round(min(m for m, _, _ in mics), 3),
            "net_charge": round(net_charge(seq), 1),
            "n_bacterial_mic": len(mics),
            "target_groups": "|".join(sorted(groups)),
        })

    # de-duplicate identical sequences, keeping the most potent record
    by_seq = {}
    for r in sorted(rows, key=lambda r: r["min_mic_ug_ml"]):
        by_seq.setdefault(r["sequence"], r)
    dedup = list(by_seq.values())
    drops["duplicate sequence"] = len(rows) - len(dedup)

    os.makedirs("data", exist_ok=True)
    cols = ["id", "sequence", "length", "label", "min_mic_ug_ml",
            "net_charge", "n_bacterial_mic", "target_groups"]
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(cols) + "\n")
        for r in dedup:
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    pos = sum(r["label"] for r in dedup)
    neg = len(dedup) - pos
    L = []
    L.append("DBAASP dataset build report")
    L.append("=" * 58)
    L.append(f"label rule: active MIC <= {ACTIVE_MAX:g} ug/mL, "
             f"inactive MIC >= {INACTIVE_MIN:g} ug/mL")
    L.append(f"measures kept: {sorted(KEEP_MEASURES)}   "
             f"targets: bacteria only")
    L.append("")
    L.append(f"records parsed : {len(files)}")
    L.append(f"kept           : {len(dedup)}")
    L.append(f"  active       : {pos}")
    L.append(f"  inactive     : {neg}")
    if neg:
        L.append(f"  ratio        : {pos/neg:.2f} : 1")
    L.append("")
    L.append("dropped:")
    for k, v in drops.most_common():
        if v:
            L.append(f"  {k:<40}{v:>7}")
    L.append("")
    L.append("activity measure types encountered (kept ones marked *):")
    for k, v in measures_seen.most_common(15):
        L.append(f"  {'*' if k in KEEP_MEASURES else ' '} {str(k):<36}{v:>7}")
    L.append("")
    L.append("units encountered (bacterial MIC only):")
    for k, v in units_seen.most_common(10):
        L.append(f"  {str(k):<40}{v:>7}")
    L.append("")
    L.append("non-bacterial / unrecognised target genera (skipped):")
    L.append("  -- if a real bacterial genus is in this list, add it to")
    L.append("     BACTERIAL_GENERA at the top of this script and rerun.")
    for k, v in unknown_genera.most_common(20):
        L.append(f"  {str(k):<40}{v:>7}")
    if unusable_conc:
        L.append("")
        L.append("concentrations that could not be parsed (sample):")
        for k, v in unusable_conc.most_common(12):
            L.append(f"  {k:<40}{v:>7}")

    if dedup:
        ls = sorted(r["length"] for r in dedup)
        L.append("")
        L.append(f"length: min {ls[0]}, median {ls[len(ls)//2]}, max {ls[-1]}")
        amp_l = [r["length"] for r in dedup if r["label"] == 1]
        non_l = [r["length"] for r in dedup if r["label"] == 0]
        amp_q = [r["net_charge"] for r in dedup if r["label"] == 1]
        non_q = [r["net_charge"] for r in dedup if r["label"] == 0]
        if amp_l and non_l:
            L.append(f"  mean length  active {sum(amp_l)/len(amp_l):.1f}  "
                     f"inactive {sum(non_l)/len(non_l):.1f}")
            L.append(f"  mean charge  active {sum(amp_q)/len(amp_q):+.1f}  "
                     f"inactive {sum(non_q)/len(non_q):+.1f}")

    text = "\n".join(L)
    print(text)
    open(REPORT, "w", encoding="utf-8").write(text)
    print(f"\nWrote {OUT} and {REPORT}")

    if dedup:
        amp_l = [r["length"] for r in dedup if r["label"] == 1]
        non_l = [r["length"] for r in dedup if r["label"] == 0]
        if amp_l and non_l:
            gap = abs(sum(amp_l)/len(amp_l) - sum(non_l)/len(non_l))
            print(f"\nSANITY: mean length gap between classes = {gap:.1f} aa")
            print("  Large gap means your model could cheat using length alone."
                  if gap > 5 else "  Small gap -- length is not a giveaway.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
