"""
ESM-2 smoke test for the AMP screening project.

Answers one question: does the protein language model actually run on this PC,
and how fast? Nothing else in the project is this heavy, so if this passes,
the rest (scikit-learn, XGBoost, Streamlit) will be fine.

Run:  python 00_smoke_test_esm2.py
"""

import platform
import sys
import time

# --- Real antimicrobial peptides (short, well known) + one negative control ---
PEPTIDES = {
    "Magainin-2":  "GIGKFLHSAKKFGKAFVGEIMNS",
    "LL-37":       "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
    "Melittin":    "GIGAVLKVLTTGLPALISWIKRKRQQ",
    "Indolicidin": "ILPWKWPWWPWRR",
    "Buforin-II":  "TRSSRAGLQFPVGRVHRLLRK",
    "Control":     "MKTAYIAKQRQISFVKSHFSRQ",   # fragment, not an AMP
}

MODEL = "facebook/esm2_t12_35M_UR50D"   # 35M params, ~150 MB. The small one on purpose.


def section(title):
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


def main():
    section("1. Environment")
    print(f"Python   : {sys.version.split()[0]}  ({platform.architecture()[0]})")
    print(f"Platform : {platform.system()} {platform.release()} / {platform.machine()}")

    if sys.version_info < (3, 9):
        print("!! Python 3.9+ required. Stop here and install a newer Python.")
        return 1

    try:
        import psutil
        gb = psutil.virtual_memory().total / 1024**3
        print(f"RAM      : {gb:.1f} GB total, "
              f"{psutil.virtual_memory().available / 1024**3:.1f} GB free")
    except ImportError:
        print("RAM      : (psutil not installed, skipping)")

    section("2. Imports")
    try:
        import torch
        print(f"torch        : {torch.__version__}")
        print(f"CUDA GPU     : {'yes - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no (CPU only - fine for this project)'}")
        print(f"CPU threads  : {torch.get_num_threads()}")
    except ImportError as e:
        print(f"!! torch missing: {e}")
        return 1

    try:
        import transformers
        from transformers import AutoTokenizer, AutoModel
        print(f"transformers : {transformers.__version__}")
    except ImportError as e:
        print(f"!! transformers missing: {e}")
        return 1

    section("3. Downloading / loading ESM-2")
    print(f"Model: {MODEL}")
    print("First run downloads ~150 MB into the HuggingFace cache. Please wait...")
    t0 = time.time()
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModel.from_pretrained(MODEL)
        model.eval()
    except Exception as e:
        print(f"\n!! Could not load the model: {type(e).__name__}: {e}")
        print("   Usually this is no internet / a proxy / a firewall blocking "
              "huggingface.co.")
        return 1
    load_s = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"OK - loaded in {load_s:.1f} s, {n_params/1e6:.1f}M parameters")

    section("4. Embedding real peptides")
    import torch
    embeddings = {}
    times = []
    for name, seq in PEPTIDES.items():
        t0 = time.time()
        batch = tokenizer(seq, return_tensors="pt")
        with torch.no_grad():
            out = model(**batch)
        # mean-pool over residues, dropping the BOS/EOS special tokens
        vec = out.last_hidden_state[0, 1:-1].mean(dim=0)
        dt = time.time() - t0
        times.append(dt)
        embeddings[name] = vec
        print(f"  {name:<12} len={len(seq):>3}  ->  vector dim {vec.shape[0]}   {dt*1000:6.0f} ms")

    section("5. Sanity check: do the embeddings mean anything?")
    # Real AMPs should look more like each other than like the non-AMP control.
    def cos(a, b):
        return torch.nn.functional.cosine_similarity(a, b, dim=0).item()

    amps = [k for k in PEPTIDES if k != "Control"]
    amp_amp = [cos(embeddings[a], embeddings[b])
               for i, a in enumerate(amps) for b in amps[i+1:]]
    amp_ctrl = [cos(embeddings[a], embeddings["Control"]) for a in amps]

    mean_in = sum(amp_amp) / len(amp_amp)
    mean_out = sum(amp_ctrl) / len(amp_ctrl)
    print(f"  mean cosine similarity, AMP vs AMP     : {mean_in: .3f}")
    print(f"  mean cosine similarity, AMP vs control : {mean_out: .3f}")
    print(f"  separation                             : {mean_in - mean_out:+.3f}")
    if mean_in > mean_out:
        print("  -> AMPs cluster together. The embeddings carry real signal.")
    else:
        print("  -> No separation on this tiny sample. Not fatal, but worth a look.")

    section("RESULT")
    avg_ms = sum(times) / len(times) * 1000
    print(f"ESM-2 runs on this PC.")
    print(f"  model load   : {load_s:.1f} s (cached and faster from now on)")
    print(f"  per peptide  : {avg_ms:.0f} ms average")
    print(f"  1,000 peptides would take roughly {avg_ms * 1000 / 1000 / 60:.1f} min "
          f"one at a time (much less when batched)")
    print(f"  embedding dim: {len(next(iter(embeddings.values())))}")
    print("\nThe canvas targets <1 s per peptide - "
          f"{'comfortably met.' if avg_ms < 1000 else 'check this, it is over budget.'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
