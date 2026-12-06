# Handover: the app layer

`app.py` is the Streamlit interface built on top of `amp_predict.py`.
`run_app.bat` just starts it. Nothing else was added, and no file of yours
was modified.

```
.venv\Scripts\python.exe -m streamlit run app.py
```

Everything in your `HANDOFF.md` is implemented. What follows is what I
decided where you left a choice open, and the two traps I walked into, so
you do not repeat them.

## How it is wired

`Predictor()` is built inside a `@st.cache_resource` function, so ESM-2 is
loaded once per session and survives every rerun. Scoring goes through a
second function under `@st.cache_data`, which takes a **tuple** of
sequences, not a list — `cache_data` hashes its arguments and a list is
unhashable. Moving a slider therefore re-filters instantly without
recomputing embeddings.

The last scored batch lives in `st.session_state["batch"]`, so changing a
threshold does not require clicking Score again. F5 clears it; pressing `R`
reruns the script and keeps it.

`parse_sequences` accepts both plain one-per-line input and FASTA, and
returns names alongside sequences. A FASTA header fills the Name column;
plain lines leave it blank.

## Decisions I made

**Two thresholds, not a ranked list.** As you argued. The shortlist shows
what passes both and ranks the survivors by `p_active`. `screening_score`
is still in the table, but only with a tooltip saying it is a ranking
heuristic — never called a selectivity or therapeutic index anywhere.

**Rejected sequences stay visible.** They keep their row in the results
frame with an empty probability and the reason in a `note` column, and they
appear in the CSV too. Silently dropping a line from a pasted list is how
someone ends up thinking they screened 40 peptides when they screened 38.

**The model card is in the sidebar, not an expander.** Your brief suggested
an expander. I put it on permanent display because the honest ROC-AUC
figures are the point of the project and a click is enough to hide them
from a reader skimming the page. Easy to change back if you disagree.

**Both probabilities are shown as a number plus a bar**, with the 0.5
threshold described as untuned. No TOXIC/NON-TOXIC labels. Under `p_toxic`
there is a line about hemolysis varying with buffer, donor and blood
storage.

**The scope line is at the top of the page**, not in an About dialog:
the tool orders candidates for testing and does not replace an MIC or
hemolysis assay.

**CSV keeps full float precision.** Ugly in Excel, correct for anything
downstream. Rounding happens only in the display.

## Two traps

**Do not add `.interactive()` to the Altair chart.** It binds the scales to
the zoom selection, which overrides `alt.Scale(domain=[0, 1])` and lets the
axes drift — we had p(active) running from −1.6 to 5.4. The marks are
clipped instead, and the chart is deliberately not zoomable.

**The repo checks out CRLF on Windows.** Anything that edits these files
from a Linux-side tool will show every tracked file as modified when only
line endings differ. Stage files explicitly rather than `git add -A`, or
you will commit a whole-repo diff that changes nothing.

## Verified against your numbers

| peptide | p_active | p_toxic | screening_score |
|---|---|---|---|
| Magainin-2 | 0.669 | 0.785 | 0.144 |
| Indolicidin-like | 0.944 | 0.984 | 0.016 |
| GSGSGSGS | 0.154 | 0.034 | 0.149 |

Identical to the table in `HANDOFF.md` to three decimals, which is the
check that the app builds features exactly the way training did.

Also tested: FASTA with headers, the length floor (`GIK` rejected with
"Too short: 3 residues, minimum is 5"), non-standard characters (`XYZ123`),
file upload, CSV export, and the empty-shortlist state.

Buforin-II, a real and well-characterised AMP, scores `p_active` 0.438 and
falls below the default threshold. Worth having ready alongside the
Magainin-2 toxicity miss if anyone asks about limitations.

## Not done

- The Magainin-2 false positive is not called out anywhere in the
  interface. `p_toxic` is presented as a probability with the assay-noise
  caveat, which was the substance of your point, but there is no note
  saying the model is specifically wrong on that peptide. Say the word and
  I will add one next to the example.
- No deployment to Streamlit Community Cloud. Your note about retraining on
  the 35M model if 1 GB of RAM is tight still stands and nothing in the app
  depends on which ESM-2 size the heads were trained with.
- `.idea/` is untracked and not in `.gitignore`. It will keep showing up in
  `git status` until someone adds it.

## Where to change things

The three dropdown examples are a dict named `EXAMPLES` at the top of
`app.py`. Column headers, number formats and the `screening_score` tooltip
are in `COLUMN_CONFIG`. The chart is `quadrant_chart`, and it is the only
place Altair is used.
