# AMP screening: honest evaluation of antimicrobial peptide predictors

Predicts, for a peptide sequence, both **P(antibacterial)** and
**P(hemolytic)**, and measures how much a conventional random train/test
split inflates those scores.

AI 2 project · dr Filip Pietluch, Wrocław University of Science and
Technology · Julia Garbera & Magdalena Mertuszka

## Results

Honest performance, on a similarity-clustered split at 40% identity,
averaged over 12 independent split repeats:

| head | ROC-AUC | inflation under a random split | peptides |
|---|---|---|---|
| activity | **0.850** | +0.025 | 11,441 |
| toxicity | **0.888** | +0.031 | 4,532 |

With physicochemical features alone the inflation is larger: **+0.034** for
activity and **+0.073** for toxicity, positive in 12 of 12 repeats in every
case. In the random split 63–64% of test peptides have a ≥40%-identity
relative sitting in the training set; in the clustered split, none do.

### Four findings

1. **The leakage effect is real.** A random split inflates ROC-AUC by
   0.025–0.073 depending on features and task, positive in 12/12 repeats.
2. **ESM-2 helps, modestly for activity and more for toxicity:** +0.016 and
   +0.048 respectively, both 12/12 repeats.
3. **Performance scales log-linearly with model size:** +0.0060 ROC-AUC per
   decade of parameters across 35M, 150M and 650M, fit residuals ±0.0003.
4. **Scaling does not close the leakage gap.** Extrapolating the slope,
   recovering the 0.034 lost to a bad split would need about 5.7 decades of
   parameters — roughly 290 trillion. Rigorous validation is worth more than
   five orders of magnitude of model size.

A fifth observation ties several of these together: where simple features
are weak for a task, the leakage effect is larger and better representations
help more. Physicochemical features leak 2.2× more on toxicity than on
activity, and ESM-2 helps 3.0× more there. Consistent with that mechanism,
but measured on two tasks only — not an established correlation.

## Running it

```
setup.bat                  # venv + dependencies + ESM-2 smoke test
run_data_full.bat          # download DBAASP (~25,500 records, 4-5 h, resumable)
run_pipeline.bat           # parse, cluster, baseline, ESM-2 for the activity head
run_repeated.bat           # 12 repeated splits, the headline numbers
run_toxicity.bat           # the toxicity head, end to end
run_toxicity_repeated.bat  # 12 repeated splits for toxicity
run_significance.bat       # paired bootstrap on a single split
```

Every script writes its own report under `data/`, which is what the numbers
above are taken from.

## The scripts

| script | does |
|---|---|
| `00_smoke_test_esm2.py` | does ESM-2 run here, and how fast |
| `01_embedding_check.py` | do the embeddings separate AMPs from non-AMPs |
| `02_scale_benchmark.py` | throughput against sequence length and batch size |
| `03_download_dbaasp.py` | resumable per-record download |
| `04_build_dataset.py` | MIC parsing, unit conversion, activity labels |
| `05_cluster_split.py` | MMseqs2 clustering, clustered and random splits |
| `06_features_baseline.py` | physicochemical baseline, both splits |
| `07_esm_model.py` | ESM-2 features, the model comparison, saved models |
| `08_significance.py` | paired bootstrap confidence intervals |
| `09_repeated_splits.py` | repeated splits — the defensible test |
| `10_build_toxicity.py` | hemolysis parsing and toxicity labels |
| `amp_common.py` | shared features and the evaluation table |
| `amp_predict.py` | the app's prediction interface |

Scripts 05–09 take `--tag tox` to run on the toxicity dataset instead.

## Label definitions

Both are configuration constants at the top of their scripts, so a
sensitivity analysis is one edit and a rerun.

**Activity** (`04_build_dataset.py`): active = MIC ≤ 32 µg/mL against at
least one bacterial species; inactive = MIC ≥ 128 µg/mL against every
measured species; the gray zone between is discarded. Only MIC measurements
against bacterial targets count — IC50, LC50, MBC and fungal or mammalian
targets are excluded. Roughly half of all measurements are in µM and are
converted via molecular weight.

**Toxicity** (`10_build_toxicity.py`): toxic = more than 20% hemolysis at
100 µg/mL or below; non-toxic = at most 20% hemolysis, tested at 100 µg/mL
or above. Erythrocytes only; cytotoxicity against cell lines is not
hemolysis. Percentage bands such as "50-60% Hemolysis" keep both bounds, so
an ambiguous band is excluded rather than guessed.

There is no single convention for either threshold in the literature, which
is itself worth noting: published work uses MIC cutoffs of 16, 32 and 100
µg/mL and hemolysis rules ranging from ">20% at any concentration" to
"HC50 ≤ 128 µg/mL".

## Limitations

- **Chemical scope.** 4,994 records (about one in five) were dropped for
  non-standard amino acids. The models do not handle D-amino acids,
  modified residues or cyclic peptides.
- **One database.** All labels come from DBAASP. Transfer to an independent
  external set was not tested.
- **One operating point.** Recall and specificity are reported at a 0.5
  threshold and the heads differ in calibration.
- **F1 is not reported for the activity head.** At a 4.45:1 class ratio the
  best constant predictor scores F1 = 0.902, above our model's 0.890. ROC-AUC,
  inactive-class recall and the Brier score are reported instead. For the
  toxicity head the constant baseline is 0.423 and F1 is informative.
- **No wet-lab validation.** The tool orders a queue for experiments. It
  does not replace an MIC assay.

## Reproducibility notes

- DBAASP retrieved 1–2 December 2026. The database is updated, so a later
  download will not reproduce these counts exactly.
- MMseqs2 is used instead of CD-HIT, which does not build on Windows.
  Parameters are tuned for short sequences: `-k 5`, sensitivity 7.5.
- XGBoost's own seed moves ROC-AUC by about 0.006 on a fixed split, which is
  comparable to some of the effects measured here. That is why every headline
  number is a mean over 12 repeats rather than a single run.
