# Handover: building the app

Everything the app needs is in `amp_predict.py`. Please import it rather
than rebuilding the feature code — the models are only valid on features
computed exactly as they were at training time, and a mismatch fails
silently: no exception, just wrong numbers.

## The whole interface

```python
from amp_predict import Predictor, SequenceRejected

p = Predictor()          # loads both models + ESM-2 once, about 10 s

r = p.predict("GIGKFLHSAKKFGKAFVGEIMNS")
# {'sequence': ..., 'length': 23, 'net_charge': 3.1,
#  'p_active': 0.669, 'p_toxic': 0.785, 'screening_score': 0.144}

rows = p.predict_many(["SEQ1", "SEQ2", ...])   # batched, much faster
card = p.model_card()                          # provenance for an About panel
```

Construct `Predictor()` **once** and keep it (in Streamlit:
`@st.cache_resource`). It holds ESM-2 in memory; rebuilding it per request
reloads the language model every time.

`predict_many` returns results in the input order. A rejected sequence comes
back as `{'sequence': ..., 'error': 'why'}` instead of probabilities, so a
pasted list with one bad line still scores the rest. `predict` raises
`SequenceRejected` instead — the message is written to be shown verbatim.

## What the three numbers mean

| field | meaning |
|---|---|
| `p_active` | probability the peptide inhibits bacteria at MIC ≤ 32 µg/mL |
| `p_toxic` | probability it causes >20% hemolysis at ≤100 µg/mL |
| `screening_score` | `p_active × (1 − p_toxic)`, for ranking candidates |

**Please do not call `screening_score` a selectivity index or a therapeutic
index anywhere in the UI.** The real selectivity index is HC50/MIC — a ratio
of two *concentrations*. We predict probabilities, not concentrations. It is
a ranking heuristic and the interface should say so.

## Four things the UI should say

1. **Show the probability, not only a verdict.** The 0.5 threshold is the
   untuned default and the two heads differ in calibration. A bar or a
   number beats "TOXIC / NON-TOXIC".
2. **Honest performance, if you show any numbers:** activity ROC-AUC
   **0.850**, toxicity **0.888**, both on a similarity-clustered split
   averaged over 12 repeats. Do not quote the random-split figures (0.875
   and 0.919) — they are inflated by construction and that is the whole
   point of the project.
3. **Scope limits.** Standard 20 amino acids, length 5–60. `amp_predict`
   enforces this and returns a readable reason; just display it.
4. **It ranks candidates for lab testing. It does not replace an MIC assay.**
   This belongs on the page, not buried in an About dialog.

## Do not rank by `screening_score` alone — it is ambiguous

Measured on real test peptides:

| peptide | p_active | p_toxic | screening_score |
|---|---|---|---|
| Magainin-2 | 0.669 | 0.785 | **0.144** |
| GSGSGSGS (inert linker) | 0.154 | 0.034 | **0.149** |

A real antimicrobial peptide and an inert synthetic linker land on the same
score for completely different reasons: one is active but predicted toxic,
the other is neither. The product collapses those two situations, so a table
sorted by it puts useless peptides next to promising-but-risky ones with
nothing to tell them apart.

Better: **filter on two thresholds instead of ranking on one number.**
Let the user set "p_active at least X" and "p_toxic at most Y" (sliders,
defaults 0.5 and 0.5), show what passes both, and rank the survivors by
`p_active`. A small scatter plot with p_active on one axis and p_toxic on
the other makes the four quadrants obvious at a glance and is probably the
single most useful view for picking peptides to test.

## Suggested shape

- a text box for one sequence, plus a textarea or file upload for many
- two threshold sliders, not a single ranked list (see above)
- the two probabilities shown side by side per row, as numbers or bars
- optionally a p_active vs p_toxic scatter plot
- `model_card()` contents in a small "About this model" expander

## A known false positive, worth surfacing honestly

On Magainin-2 the toxicity head predicts 0.785, but the published figure is
about 2% hemolysis at 50 µg/mL — comfortably non-toxic under our own label
rule. The model is wrong on a well-known peptide.

Part of the reason is that hemolysis is assay-dependent: magainins are
inactive against human erythrocytes in PBS yet active in other buffers, and
susceptibility varies with how long the blood has been stored and between
donors. DBAASP aggregates measurements across papers and conditions, so the
label itself carries real noise.

The practical consequence for the UI: do not present p_toxic as a verdict.
Show it as a probability, and consider a line saying hemolysis measurements
vary with assay conditions.

## Dependencies

`requirements.txt` covers it. Note the extra index for CPU-only torch:

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Without that flag pip pulls the CUDA build, which is about 2.5 GB instead of
roughly 250 MB.

## If you deploy to Streamlit Community Cloud

The free tier is roughly 1 GB of RAM. ESM-2 150M (~600 MB of weights) plus
torch is tight. If it will not start, retrain both heads on the 35M model —
it costs 0.004 ROC-AUC, which nobody will notice:

```
python 07_esm_model.py --model facebook/esm2_t12_35M_UR50D
python 07_esm_model.py --tag tox --model facebook/esm2_t12_35M_UR50D
```

`Predictor()` refuses to start if the two heads were trained on different
ESM-2 sizes, and the error message tells you exactly which commands to run.

## Running it locally first

Use the project's own virtual environment, not a system Python — torch,
transformers and xgboost are installed only in the venv:

```
cd C:\Users\mag2m\Desktop\AI2
.venv\Scripts\python.exe amp_predict.py
```

(In PowerShell a file in the current folder needs a `.\` prefix:
`.\.venv\Scripts\python.exe`. In Git Bash or cmd it does not.)

`amp_predict` resolves `models/` against its own location, so you can import
it from an app living in any folder.

That prints the model card and scores four test peptides, including one that
must be rejected. If that works, the app layer is all that is left.
