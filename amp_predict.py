r"""
Prediction interface for the app. Import this; do not reimplement it.

WHY THIS FILE EXISTS: a model is only valid on features computed exactly the
way they were at training time. If the app recomputes net charge, or pools
ESM-2 embeddings slightly differently, or concatenates the two blocks in the
other order, predictions degrade silently -- no exception, just wrong
numbers. So feature construction lives here, shared with the training code
(`amp_common.physchem` is literally the same function).

USAGE

    from amp_predict import Predictor

    p = Predictor()                      # loads both models once, ~10 s
    r = p.predict("GIGKFLHSAKKFGKAFVGEIMNS")
    r["p_active"]          # 0.0-1.0, probability of antibacterial activity
    r["p_toxic"]           # 0.0-1.0, probability of hemolysis
    r["screening_score"]   # p_active * (1 - p_toxic), for ranking only

    p.predict_many(["SEQ1", "SEQ2", ...])   # batched, much faster per peptide

WHAT THE NUMBERS MEAN, and what they do not

  p_active    trained on: active = MIC <= 32 ug/mL against at least one
              bacterial species; inactive = MIC >= 128 ug/mL against all.
              Honest performance ROC-AUC 0.850 (clustered split, 12 repeats).

  p_toxic     trained on: toxic = more than 20% hemolysis at 100 ug/mL or
              below; non-toxic = at most 20% at 100 ug/mL or above.
              Honest performance ROC-AUC 0.888 (clustered split, 12 repeats).

  screening_score is a RANKING HEURISTIC, not a therapeutic index. The real
  selectivity index is HC50/MIC, a ratio of two CONCENTRATIONS. We predict
  probabilities, not concentrations, so this product cannot be labelled a
  selectivity or therapeutic index anywhere in the interface. Call it a
  screening score and say what it is.

LIMITS TO SURFACE IN THE UI

  * Standard 20 amino acids only. D-amino acids, modified residues and
    cyclic peptides are rejected -- that excluded about 20% of DBAASP.
  * Sequence length 5-60.
  * The 0.5 decision threshold is NOT tuned. It is the default, and the two
    heads differ in calibration. Show the probability, not just a verdict.
  * This ranks candidates for lab testing. It does not replace an MIC assay.
"""

import os
import pickle
import sys

import numpy as np

# Resolve everything against THIS FILE's folder, never the working
# directory. A Streamlit app, a notebook or an editor's run button can each
# start the process somewhere else entirely, and "models/..." would then
# point at nothing.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import amp_common as C

MODELS_DIR = os.path.join(HERE, "models")
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 5, 60
BATCH = 16


class SequenceRejected(ValueError):
    """The sequence is outside what the models were trained on."""


def check_sequence(seq):
    """Return the cleaned sequence, or raise SequenceRejected with a reason
    the UI can show the user verbatim."""
    if seq is None:
        raise SequenceRejected("No sequence given.")
    s = "".join(seq.split()).upper()
    if not s:
        raise SequenceRejected("No sequence given.")
    bad = sorted(set(s) - STANDARD)
    if bad:
        raise SequenceRejected(
            f"Contains characters the model cannot read: {', '.join(bad)}. "
            "Only the 20 standard amino acids are supported — no D-amino "
            "acids, modified residues or cyclic peptides.")
    if len(s) < MIN_LEN:
        raise SequenceRejected(
            f"Too short: {len(s)} residues, minimum is {MIN_LEN}.")
    if len(s) > MAX_LEN:
        raise SequenceRejected(
            f"Too long: {len(s)} residues, maximum is {MAX_LEN}. The models "
            "were trained on peptides, not proteins.")
    return s


class Predictor:
    def __init__(self, models_dir=MODELS_DIR):
        self.activity = self._load(os.path.join(models_dir,
                                                "activity_model.pkl"))
        self.toxicity = self._load(os.path.join(models_dir, "tox_model.pkl"))

        a, t = self.activity["esm_model"], self.toxicity["esm_model"]
        if a != t:
            raise RuntimeError(
                f"The two heads were trained on different ESM-2 models:\n"
                f"  activity: {a}\n  toxicity: {t}\n"
                f"Retrain one of them so both match, otherwise the app has "
                f"to load two language models. Rerun:\n"
                f"  07_esm_model.py --model {t}\n"
                f"  07_esm_model.py --tag tox --model {t}")
        self.esm_name = a
        self._tok = None
        self._esm = None

    @staticmethod
    def _load(path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found.\n"
                f"If that folder exists, the model files are simply not built "
                f"yet — run, from the project folder:\n"
                f"  .venv\\Scripts\\python.exe 07_esm_model.py "
                f"--model facebook/esm2_t30_150M_UR50D\n"
                f"  .venv\\Scripts\\python.exe 07_esm_model.py --tag tox "
                f"--model facebook/esm2_t30_150M_UR50D")
        with open(path, "rb") as f:
            return pickle.load(f)

    def _ensure_esm(self):
        if self._esm is None:
            from transformers import AutoModel, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.esm_name)
            self._esm = AutoModel.from_pretrained(self.esm_name)
            self._esm.eval()

    def _embed(self, seqs):
        """Mean-pool over real residues only. Must stay identical to the
        pooling in 07_esm_model.py: drop BOS and EOS, mask the padding."""
        import torch
        self._ensure_esm()
        out = []
        for i in range(0, len(seqs), BATCH):
            enc = self._tok(seqs[i:i + BATCH], return_tensors="pt",
                            padding=True, truncation=True, max_length=1024)
            with torch.no_grad():
                h = self._esm(**enc).last_hidden_state
            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0
            for j, n in enumerate(enc["attention_mask"].sum(dim=1)):
                mask[j, n - 1] = 0
            m = mask.unsqueeze(-1).float()
            out.append(((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)).numpy())
        return np.vstack(out).astype(np.float32)

    def _features(self, seqs):
        """ESM block first, physicochemical block second — the order the
        models were trained with (`feature_order` in the pickle)."""
        Xe = self._embed(seqs)
        Xp = np.array([C.physchem(s) for s in seqs], dtype=np.float64)
        X = np.hstack([Xe, Xp])
        expected = self.activity["esm_dim"] + len(self.activity["physchem_names"])
        if X.shape[1] != expected:
            raise RuntimeError(
                f"Built {X.shape[1]} features but the model expects "
                f"{expected}. amp_common.py has changed since training — "
                f"retrain, or restore the version that was trained with.")
        return X

    def predict_many(self, sequences):
        """Score a list of sequences. Rejected ones come back with an
        'error' key instead of probabilities, in the original order."""
        cleaned, index, results = [], [], [None] * len(sequences)
        for i, raw in enumerate(sequences):
            try:
                cleaned.append(check_sequence(raw))
                index.append(i)
            except SequenceRejected as e:
                results[i] = {"sequence": raw, "error": str(e)}
        if cleaned:
            X = self._features(cleaned)
            pa = self.activity["model"].predict_proba(X)[:, 1]
            pt = self.toxicity["model"].predict_proba(X)[:, 1]
            for k, i in enumerate(index):
                results[i] = {
                    "sequence": cleaned[k],
                    "length": len(cleaned[k]),
                    "net_charge": round(C.physchem(cleaned[k])[2], 1),
                    "p_active": float(pa[k]),
                    "p_toxic": float(pt[k]),
                    "screening_score": float(pa[k] * (1.0 - pt[k])),
                }
        return results

    def predict(self, sequence):
        r = self.predict_many([sequence])[0]
        if "error" in r:
            raise SequenceRejected(r["error"])
        return r

    def model_card(self):
        """Everything the UI should be able to display about provenance."""
        return {
            "esm_model": self.esm_name,
            "activity": {
                "classifier": self.activity.get("classifier"),
                "n_train": self.activity.get("n_train"),
                "label_rule": "active = MIC <= 32 ug/mL (bacterial targets)",
                "honest_roc_auc": 0.850,
            },
            "toxicity": {
                "classifier": self.toxicity.get("classifier"),
                "n_train": self.toxicity.get("n_train"),
                "label_rule": ">20% hemolysis at <=100 ug/mL = toxic",
                "honest_roc_auc": 0.888,
            },
            "evaluation": "similarity-clustered split at 40% identity, "
                          "mean of 12 repeats",
            "data_source": "DBAASP, retrieved 1-2 December 2026",
        }


if __name__ == "__main__":
    import json
    p = Predictor()
    print(json.dumps(p.model_card(), indent=2))
    for s in ["GIGKFLHSAKKFGKAFVGEIMNS", "ILPWKWPWWPWRR", "GSGSGSGS", "XYZ123"]:
        try:
            r = p.predict(s)
            print(f"{s:<26} active {r['p_active']:.3f}  "
                  f"toxic {r['p_toxic']:.3f}  score {r['screening_score']:.3f}")
        except SequenceRejected as e:
            print(f"{s:<26} rejected: {e}")
