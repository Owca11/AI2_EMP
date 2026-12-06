"""
Streamlit interface for the AMP screening tool.

Run from the project folder:

    .venv\\Scripts\\python.exe -m streamlit run app.py

All prediction logic lives in amp_predict.py and is imported, never
reimplemented -- the models are only valid on features built exactly as they
were at training time.
"""

import io

import altair as alt
import pandas as pd
import streamlit as st

from amp_predict import Predictor, SequenceRejected, MIN_LEN, MAX_LEN

st.set_page_config(page_title="AMP Screening Tool", page_icon="🧬",
                   layout="wide")

EXAMPLES = {
    "Magainin-2 (known AMP)": "GIGKFLHSAKKFGKAFVGEIMNS",
    "Indolicidin-like": "ILPWKWPWWPWRR",
    "GSGSGSGS (inert linker)": "GSGSGSGS",
}


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading ESM-2 and both models (~10 s)...")
def get_predictor():
    """Built once per session. Holds ESM-2 in memory -- never rebuild it
    per request."""
    return Predictor()


@st.cache_data(show_spinner=False)
def score(sequences):
    """Cached so re-running with the same input is instant. Returns the raw
    list of dicts from predict_many, in input order."""
    return get_predictor().predict_many(list(sequences))


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def parse_sequences(text):
    """Accept one sequence per line, or FASTA. Returns (names, sequences)."""
    names, seqs = [], []
    current_name, current_seq = None, []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_seq:
                names.append(current_name)
                seqs.append("".join(current_seq))
                current_seq = []
            current_name = line[1:].strip() or None
        else:
            if current_name is None and not current_seq:
                names.append(None)
                seqs.append(line)
            else:
                current_seq.append(line)

    if current_seq:
        names.append(current_name)
        seqs.append("".join(current_seq))

    return names, seqs


def results_frame(names, results):
    """Flatten predict_many output into a DataFrame, keeping rejected rows."""
    rows = []
    for name, r in zip(names, results):
        row = {"name": name or "", "sequence": r["sequence"]}
        if "error" in r:
            row.update({"length": None, "net_charge": None, "p_active": None,
                        "p_toxic": None, "screening_score": None,
                        "note": r["error"]})
        else:
            row.update({"length": r["length"], "net_charge": r["net_charge"],
                        "p_active": r["p_active"], "p_toxic": r["p_toxic"],
                        "screening_score": r["screening_score"], "note": ""})
        rows.append(row)
    return pd.DataFrame(rows)


def probability_bar(label, value, caption):
    """A probability shown as a number and a bar -- never as a verdict."""
    st.markdown(f"**{label}**")
    st.markdown(f"<span style='font-size:2.4rem;font-weight:600'>"
                f"{value:.3f}</span>", unsafe_allow_html=True)
    st.progress(float(value))
    st.caption(caption)


def quadrant_chart(df, min_active, max_toxic):
    """p_active vs p_toxic, with the two thresholds drawn as rules. The four
    quadrants are the point of this view."""
    data = df.dropna(subset=["p_active", "p_toxic"]).copy()
    if data.empty:
        return None

    passes = ((data["p_active"] >= min_active)
              & (data["p_toxic"] <= max_toxic))
    data["status"] = passes.map({True: "passes both",
                                 False: "below threshold"})
    data["label"] = data.apply(
        lambda r: r["name"] if r["name"] else r["sequence"], axis=1)

    points = alt.Chart(data).mark_circle(size=130, opacity=0.85, clip=True).encode(
        x=alt.X("p_active:Q", title="p(active)",
                scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("p_toxic:Q", title="p(toxic)",
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "status:N", title="Thresholds",
            scale=alt.Scale(domain=["passes both", "below threshold"],
                            range=["#1f9d55", "#9aa0a6"])),
        tooltip=[alt.Tooltip("label:N", title="peptide"),
                 alt.Tooltip("sequence:N"),
                 alt.Tooltip("p_active:Q", format=".3f"),
                 alt.Tooltip("p_toxic:Q", format=".3f"),
                 alt.Tooltip("length:Q"),
                 alt.Tooltip("net_charge:Q", title="net charge")],
    )

    v = alt.Chart(pd.DataFrame({"x": [min_active]})).mark_rule(
        strokeDash=[5, 5], color="#888").encode(x="x:Q")
    h = alt.Chart(pd.DataFrame({"y": [max_toxic]})).mark_rule(
        strokeDash=[5, 5], color="#888").encode(y="y:Q")

    return (points + v + h).properties(height=420)


COLUMN_CONFIG = {
    "name": st.column_config.TextColumn("Name", width="small"),
    "sequence": st.column_config.TextColumn("Sequence", width="medium"),
    "length": st.column_config.NumberColumn("Len", width="small"),
    "net_charge": st.column_config.NumberColumn("Charge", format="%.1f",
                                                width="small"),
    "p_active": st.column_config.ProgressColumn(
        "p(active)", min_value=0.0, max_value=1.0, format="%.3f"),
    "p_toxic": st.column_config.ProgressColumn(
        "p(toxic)", min_value=0.0, max_value=1.0, format="%.3f"),
    "screening_score": st.column_config.NumberColumn(
        "Screening score", format="%.3f",
        help="p(active) x (1 - p(toxic)). A ranking heuristic only -- "
             "not a selectivity or therapeutic index."),
    "note": st.column_config.TextColumn("Note", width="large"),
}


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Screening thresholds")
    st.caption("The 0.5 default is untuned, and the two heads differ in "
               "calibration. Move these to see how the shortlist changes.")
    min_active = st.slider("Minimum p(active)", 0.0, 1.0, 0.5, 0.05)
    max_toxic = st.slider("Maximum p(toxic)", 0.0, 1.0, 0.5, 0.05)

    st.divider()
    st.subheader("About this model")

    try:
        card = get_predictor().model_card()
    except Exception:
        card = None

    if card:
        st.markdown(f"""
**Embeddings** `{card['esm_model']}` (pretrained, not fine-tuned)

**Activity head** {card['activity']['classifier']},
n = {card['activity']['n_train']}
*{card['activity']['label_rule']}*
Honest ROC-AUC **{card['activity']['honest_roc_auc']:.3f}**

**Toxicity head** {card['toxicity']['classifier']},
n = {card['toxicity']['n_train']}
*{card['toxicity']['label_rule']}*
Honest ROC-AUC **{card['toxicity']['honest_roc_auc']:.3f}**

**Evaluation** {card['evaluation']}

**Data** {card['data_source']}
""")
        st.caption("Both ROC-AUC figures come from a similarity-clustered "
                   "split, so no test peptide closely resembles anything in "
                   "training. A random split scores higher, but that number "
                   "is inflated by construction.")

    st.divider()
    st.caption(f"Accepts the 20 standard amino acids, length "
               f"{MIN_LEN}-{MAX_LEN}. D-amino acids, modified residues and "
               f"cyclic peptides are rejected.")


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.title("Antimicrobial Peptide Screening Tool")
st.markdown("Predicts **antibacterial activity** and **hemolytic toxicity** "
            "from sequence alone, to rank candidates for the lab.")
st.info("This tool orders candidates for testing. It does not replace an MIC "
        "or hemolysis assay, and no prediction here is evidence of activity "
        "or safety.", icon=":material/science:")

single_tab, batch_tab = st.tabs(["Single peptide", "Batch screening"])


# --------------------------------------------------------------------------
# Single peptide
# --------------------------------------------------------------------------

with single_tab:
    choice = st.selectbox("Load an example", ["-- type your own --",
                                              *EXAMPLES])
    default = EXAMPLES.get(choice, "")

    sequence = st.text_input(
        "Peptide sequence", value=default,
        placeholder="GIGKFLHSAKKFGKAFVGEIMNS").strip()

    if sequence:
        try:
            r = score((sequence,))[0]
            if "error" in r:
                raise SequenceRejected(r["error"])
        except SequenceRejected as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Could not score this sequence: {e}")
        else:
            a, b, c = st.columns(3)
            with a:
                probability_bar(
                    "Antibacterial activity", r["p_active"],
                    "Probability of MIC <= 32 ug/mL against at least one "
                    "bacterial species.")
            with b:
                probability_bar(
                    "Hemolytic toxicity", r["p_toxic"],
                    "Probability of >20% hemolysis at <=100 ug/mL. Hemolysis "
                    "measurements vary with buffer, donor and blood storage, "
                    "so treat this as a probability, not a verdict.")
            with c:
                st.markdown("**Sequence properties**")
                st.metric("Length", f"{r['length']} aa")
                st.metric("Net charge", f"{r['net_charge']:+.1f}")
                st.caption(f"Screening score "
                           f"{r['screening_score']:.3f} — a ranking "
                           f"heuristic, p(active) x (1 - p(toxic)).")

            passes = (r["p_active"] >= min_active
                      and r["p_toxic"] <= max_toxic)
            if passes:
                st.success(
                    f"Passes both current thresholds "
                    f"(p(active) >= {min_active:.2f}, "
                    f"p(toxic) <= {max_toxic:.2f}).")
            else:
                st.warning(
                    f"Does not pass both current thresholds "
                    f"(p(active) >= {min_active:.2f}, "
                    f"p(toxic) <= {max_toxic:.2f}).")


# --------------------------------------------------------------------------
# Batch screening
# --------------------------------------------------------------------------

with batch_tab:
    st.markdown("Paste one sequence per line, or FASTA. A line the model "
                "cannot read is reported and the rest are still scored.")

    left, right = st.columns([2, 1])
    with left:
        text = st.text_area(
            "Sequences", height=200,
            placeholder="GIGKFLHSAKKFGKAFVGEIMNS\nILPWKWPWWPWRR\nGSGSGSGS")
    with right:
        upload = st.file_uploader("...or upload a .txt / .fasta file",
                                  type=["txt", "fasta", "fa", "faa", "seq"])
        if upload is not None:
            text = io.TextIOWrapper(upload, encoding="utf-8",
                                    errors="replace").read()
            st.success(f"Loaded {upload.name}")

    names, sequences = parse_sequences(text or "")

    if not sequences:
        st.caption("Nothing to score yet.")
    elif st.button(f"Score {len(sequences)} sequence"
                   f"{'s' if len(sequences) != 1 else ''}",
                   type="primary"):
        st.session_state["batch"] = (names, sequences)

    if "batch" in st.session_state:
        names, sequences = st.session_state["batch"]
        try:
            with st.spinner(f"Scoring {len(sequences)} sequences..."):
                results = score(tuple(sequences))
        except Exception as e:
            st.error(f"Scoring failed: {e}")
        else:
            df = results_frame(names, results)
            scored = df.dropna(subset=["p_active"])
            rejected = df[df["note"] != ""]

            st.subheader("Shortlist")
            st.caption(f"Peptides with p(active) >= {min_active:.2f} and "
                       f"p(toxic) <= {max_toxic:.2f}, ranked by p(active). "
                       f"Filtering on two thresholds separates a promising "
                       f"but risky peptide from an inert one — a single "
                       f"ranked score cannot.")

            shortlist = scored[
                (scored["p_active"] >= min_active)
                & (scored["p_toxic"] <= max_toxic)
            ].sort_values("p_active", ascending=False)

            if shortlist.empty:
                st.warning("No peptide passes both thresholds. Loosen them "
                           "in the sidebar to see what is closest.")
            else:
                st.dataframe(
                    shortlist.drop(columns=["note"]),
                    hide_index=True, use_container_width=True,
                    column_config=COLUMN_CONFIG)
                st.caption(f"{len(shortlist)} of {len(scored)} scored "
                           f"peptides pass.")

            chart = quadrant_chart(scored, min_active, max_toxic)
            if chart is not None:
                st.subheader("Activity against toxicity")
                st.altair_chart(chart, use_container_width=True)
                st.caption("Bottom right is the region worth testing: likely "
                           "active, unlikely to be hemolytic. Dashed lines "
                           "are the current thresholds.")

            with st.expander(f"All {len(scored)} scored peptides"):
                st.dataframe(
                    scored.sort_values("p_active", ascending=False)
                          .drop(columns=["note"]),
                    hide_index=True, use_container_width=True,
                    column_config=COLUMN_CONFIG)

            if not rejected.empty:
                with st.expander(f"{len(rejected)} sequence"
                             f"{'s' if len(rejected) != 1 else ''} not scored"):
                    st.dataframe(
                        rejected[["name", "sequence", "note"]],
                        hide_index=True, use_container_width=True,
                        column_config=COLUMN_CONFIG)

            st.download_button(
                "Download all results (CSV)",
                df.to_csv(index=False).encode("utf-8"),
                file_name="amp_screening_results.csv", mime="text/csv")
