r"""
Will ESM-2 handle the REAL dataset, not 6 peptides?

The smoke test timed 13-37 residue peptides. Two things change at scale:
  * UniProt negatives are full proteins (300-1000+ residues) and attention
    cost grows with the SQUARE of length.
  * Batching changes throughput a lot.

This measures both and extrapolates to your actual pipeline size.
It also contains a correctly-masked batched embedding function -- reuse it,
because naive batching silently averages padding tokens into your vectors.

Run:  .venv\Scripts\python.exe 02_scale_benchmark.py
"""

import random
import sys
import time

MODEL = "facebook/esm2_t12_35M_UR50D"
AA = "ACDEFGHIKLMNPQRSTVWY"

# Roughly what you'll actually process
N_AMPS = 20_000        # DBAASP scale
N_NEGATIVES = 20_000   # matched negatives


def section(t):
    print("\n" + "=" * 66)
    print(t)
    print("=" * 66)


def embed_batch(seqs, tok, model, torch):
    """Mean-pool ESM-2 embeddings over real residues only.

    The attention_mask matters: without it, padding tokens get averaged
    into short sequences' vectors and quietly corrupt them.
    """
    enc = tok(seqs, return_tensors="pt", padding=True, truncation=True,
              max_length=1024)
    with torch.no_grad():
        out = model(**enc)
    h = out.last_hidden_state                     # (B, L, D)
    mask = enc["attention_mask"].clone()
    mask[:, 0] = 0                                # drop BOS
    for i, n in enumerate(enc["attention_mask"].sum(dim=1)):
        mask[i, n - 1] = 0                        # drop EOS
    m = mask.unsqueeze(-1).float()
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)


def main():
    import torch
    from transformers import AutoTokenizer, AutoModel
    try:
        import psutil
        rss = lambda: psutil.Process().memory_info().rss / 1024**3
    except ImportError:
        rss = lambda: float("nan")

    random.seed(0)

    section("Setup")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    print(f"threads: {torch.get_num_threads()}   RSS after load: {rss():.2f} GB")

    section("1. How does cost scale with sequence length?")
    print(f"{'length':>8}{'ms/seq':>12}{'ms per 100 aa':>16}")
    per_len = {}
    for L in (20, 50, 100, 200, 400, 800):
        seqs = ["".join(random.choice(AA) for _ in range(L)) for _ in range(4)]
        embed_batch(seqs[:1], tok, model, torch)          # warm up
        t0 = time.time()
        for s in seqs:
            embed_batch([s], tok, model, torch)
        ms = (time.time() - t0) / len(seqs) * 1000
        per_len[L] = ms
        print(f"{L:>8}{ms:>12.0f}{ms / L * 100:>16.1f}")
    growth = per_len[800] / per_len[20]
    print(f"\n  800aa costs {growth:.0f}x a 20aa peptide "
          f"(linear would be 40x, pure quadratic 1600x)")

    section("2. Does batching help?")
    peptides = ["".join(random.choice(AA) for _ in range(random.randint(12, 45)))
                for _ in range(256)]
    print(f"{'batch size':>12}{'total s':>10}{'ms/seq':>10}{'speedup':>10}")
    base = None
    for bs in (1, 8, 32, 64):
        t0 = time.time()
        for i in range(0, 128, bs):
            embed_batch(peptides[i:i + bs], tok, model, torch)
        dt = time.time() - t0
        ms = dt / 128 * 1000
        base = base or ms
        print(f"{bs:>12}{dt:>10.1f}{ms:>10.1f}{base / ms:>9.1f}x")
    best_ms = ms

    section("3. Your actual pipeline")
    # AMPs: short. Negatives: assume you sample length-matched fragments.
    amp_s = N_AMPS * best_ms / 1000
    neg_frag_s = N_NEGATIVES * best_ms / 1000
    # vs. embedding negatives as WHOLE proteins (~350 aa average)
    whole_ms = per_len[400] * 0.85
    neg_whole_s = N_NEGATIVES * whole_ms / 1000

    print(f"  {N_AMPS:,} peptides (short)                : {amp_s/60:>7.1f} min")
    print(f"  {N_NEGATIVES:,} negatives as length-matched frags: {neg_frag_s/60:>7.1f} min")
    print(f"  ---> total, fragment approach            : {(amp_s+neg_frag_s)/60:>7.1f} min")
    print()
    print(f"  {N_NEGATIVES:,} negatives as WHOLE proteins     : {neg_whole_s/60:>7.1f} min")
    print(f"  ---> total, whole-protein approach       : {(amp_s+neg_whole_s)/60:>7.1f} min")
    print(f"\n  whole proteins cost {neg_whole_s/max(neg_frag_s,1e-9):.0f}x more "
          f"for the negatives alone")

    section("4. Memory")
    print(f"  RSS now: {rss():.2f} GB")
    print("  Embeddings to store, float32:")
    for n, label in ((N_AMPS + N_NEGATIVES, "35M model, dim 480"),):
        print(f"    {label}: {n * 480 * 4 / 1024**2:.0f} MB  (fine)")
    print(f"    650M model, dim 1280: "
          f"{(N_AMPS+N_NEGATIVES) * 1280 * 4 / 1024**2:.0f} MB  (still fine)")
    print("\n  Embed once, save to .npy, never recompute. Training on cached")
    print("  features is seconds, so iterate on the classifier, not the LM.")

    section("VERDICT")
    total_min = (amp_s + neg_frag_s) / 60
    print(f"One full pass over 40,000 sequences: about {total_min:.0f} minutes")
    print(f"with batch size 64 and length-matched negatives.")
    print()
    print("Scaling to bigger ESM-2 models (rough, measure before trusting):")
    print(f"  150M params : ~4x slower  -> ~{total_min*4:.0f} min")
    print(f"  650M params : ~18x slower -> ~{total_min*18:.0f} min")
    print()
    print("All one-off costs. Compute is not this project's bottleneck.")
    print("Sample length-matched fragments for negatives -- it is far cheaper")
    print("AND it stops the model learning 'long = not an AMP' instead of biology.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
