r"""
Does ESM-2 actually separate AMPs from non-AMPs?

Follow-up to 00_smoke_test_esm2.py. That script proved the model runs.
This one asks whether its embeddings carry usable signal -- and fixes two
mistakes in the first version's sanity check:

  1. The old "control" (TEM-1 N-terminus, MKTAYIAKQRQISFVKSHFSRQ) has net
     charge about +5 -- as cationic as the AMPs. A useless negative.
  2. Raw cosine similarity on mean-pooled embeddings is near-useless:
     protein LM embeddings are anisotropic, so everything sits around 0.85
     similarity to everything. Centering the vectors fixes this.

Run:  .venv\Scripts\python.exe 01_embedding_check.py
"""

import sys
import time

AMPS = {
    "Magainin-2":  "GIGKFLHSAKKFGKAFVGEIMNS",
    "LL-37":       "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
    "Melittin":    "GIGAVLKVLTTGLPALISWIKRKRQQ",
    "Indolicidin": "ILPWKWPWWPWRR",
    "Buforin-II":  "TRSSRAGLQFPVGRVHRLLRK",
    "Cecropin-B":  "KWKVFKKIEKMGRNIRNGIVKAGPAIAVLGEAKAL",
}

NON_AMPS = {
    "Insulin-A":   "GIVEQCCTSICSLYQLENYCN",      # net -2
    "Abeta-1-20":  "DAEFRHDSGYEVHHQKLVFF",       # net -2
    "Glucagon":    "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT",
    "GS-linker":   "GSGSGSGSGSGSGSGS",           # synthetic, featureless
    "Acidic-tail": "EDDSDEEMSDEEDSDEEMSD",       # strongly anionic
}

# Kept separately on purpose: cationic but not an AMP. Should be hard.
HARD_NEGATIVE = {"TEM1-Nterm": "MKTAYIAKQRQISFVKSHFSRQ"}   # net +5

MODEL = "facebook/esm2_t12_35M_UR50D"


def net_charge(seq):
    return (seq.count("K") + seq.count("R") + 0.1 * seq.count("H")
            - seq.count("D") - seq.count("E"))


def section(t):
    print("\n" + "=" * 64)
    print(t)
    print("=" * 64)


def main():
    import torch
    from transformers import AutoTokenizer, AutoModel

    section("Loading ESM-2 (cached)")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    print(f"loaded in {time.time() - t0:.1f} s")

    allseqs = {**AMPS, **NON_AMPS, **HARD_NEGATIVE}
    labels = ({k: "AMP" for k in AMPS} | {k: "non-AMP" for k in NON_AMPS}
              | {k: "hard-neg" for k in HARD_NEGATIVE})

    section("Sequences")
    print(f"{'name':<14}{'class':<10}{'len':>5}{'net charge':>12}")
    for k, s in allseqs.items():
        print(f"{k:<14}{labels[k]:<10}{len(s):>5}{net_charge(s):>+12.1f}")

    section("Embedding")
    vecs = {}
    for k, s in allseqs.items():
        with torch.no_grad():
            out = model(**tok(s, return_tensors="pt"))
        vecs[k] = out.last_hidden_state[0, 1:-1].mean(dim=0)
    print(f"{len(vecs)} peptides embedded, dim {len(next(iter(vecs.values())))}")

    # --- the fix: center the embeddings before comparing ---
    stacked = torch.stack(list(vecs.values()))
    centre = stacked.mean(dim=0)
    cvecs = {k: v - centre for k, v in vecs.items()}

    def cos(a, b):
        return torch.nn.functional.cosine_similarity(a, b, dim=0).item()

    def report(tag, vd):
        amp = list(AMPS)
        non = list(NON_AMPS)
        within = [cos(vd[a], vd[b]) for i, a in enumerate(amp) for b in amp[i+1:]]
        across = [cos(vd[a], vd[b]) for a in amp for b in non]
        wi, ac = sum(within)/len(within), sum(across)/len(across)
        print(f"  {tag}")
        print(f"    AMP <-> AMP      : {wi:+.3f}")
        print(f"    AMP <-> non-AMP  : {ac:+.3f}")
        print(f"    separation       : {wi - ac:+.3f}")
        return wi - ac

    section("Cosine similarity: raw vs centered")
    raw = report("RAW (what the first test did)", vecs)
    print()
    cen = report("CENTERED", cvecs)

    print(f"\n  centering improved separation by {cen - raw:+.3f}")

    section("Where does the hard negative land?")
    hn = list(HARD_NEGATIVE)[0]
    to_amp = sum(cos(cvecs[hn], cvecs[a]) for a in AMPS) / len(AMPS)
    to_non = sum(cos(cvecs[hn], cvecs[n]) for n in NON_AMPS) / len(NON_AMPS)
    print(f"  {hn} (cationic, not an AMP)")
    print(f"    similarity to AMPs     : {to_amp:+.3f}")
    print(f"    similarity to non-AMPs : {to_non:+.3f}")
    print(f"  -> leans {'AMP (a false positive risk)' if to_amp > to_non else 'non-AMP (good)'}")

    section("Baseline comparison: can net charge alone do this?")
    amp_q = sum(net_charge(s) for s in AMPS.values()) / len(AMPS)
    non_q = sum(net_charge(s) for s in NON_AMPS.values()) / len(NON_AMPS)
    print(f"  mean net charge, AMPs     : {amp_q:+.1f}")
    print(f"  mean net charge, non-AMPs : {non_q:+.1f}")
    print(f"  gap                       : {amp_q - non_q:+.1f}")
    print("  -> charge alone separates these easily. This is why the")
    print("     physicochemical baseline must be built before ESM-2:")
    print("     ESM-2 has to beat THIS, not beat random guessing.")

    section("VERDICT")
    if cen > 0.05:
        print("Centered ESM-2 embeddings separate AMPs from non-AMPs. Signal is there.")
    else:
        print("Weak separation even centered. Expected on n=12 -- judge this")
        print("properly with a trained classifier on real data, not 12 peptides.")
    print("\nNote: 12 peptides is an illustration, not evidence. The real")
    print("answer comes from the clustered-split evaluation on DBAASP.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
