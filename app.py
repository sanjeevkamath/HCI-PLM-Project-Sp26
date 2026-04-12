import re
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from esm_test import load_model, run_analysis

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
DEFAULT_SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
DEFAULT_MUT_POS = 5
DEFAULT_MUT_TO = "F"
REPR_LAYER = 6


@st.cache_resource
def get_model():
    return load_model()


st.title("Protein Mutation Analyzer")
st.markdown(
    "Analyze the effect of a point mutation using ESM-2 protein language model. "
    "The contact map and residue importance scores are computed via pseudo-log-likelihood attribution."
)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Mutation Parameters")

    sequence_input = st.text_input(
        "Protein sequence",
        value=DEFAULT_SEQUENCE,
        help="Single-letter amino acid sequence (standard 20 AAs)",
    ).upper()

    seq_len = len(sequence_input) if sequence_input else 1

    mut_pos = st.number_input(
        "Mutation position (1-indexed)",
        min_value=1,
        max_value=max(seq_len, 1),
        value=min(DEFAULT_MUT_POS, seq_len),
        step=1,
    )

    # Auto-populate wildtype residue from sequence
    auto_wt = sequence_input[mut_pos - 1] if sequence_input and 1 <= mut_pos <= len(sequence_input) else ""
    mut_from = st.text_input(
        "Wildtype residue",
        value=auto_wt,
        max_chars=1,
        help="Auto-populated from the sequence at the selected position",
    ).upper()

    mut_to = st.text_input(
        "Mutant residue",
        value=DEFAULT_MUT_TO,
        max_chars=1,
        help="The amino acid to substitute at the mutation position",
    ).upper()

    run_button = st.button("Create Visualization", type="primary", use_container_width=True)

# ── Main panel ─────────────────────────────────────────────────────────────────
if run_button:
    # Validate inputs
    errors = []

    if not sequence_input:
        errors.append("Protein sequence cannot be empty.")
    else:
        invalid_chars = set(sequence_input) - VALID_AA
        if invalid_chars:
            errors.append(f"Sequence contains invalid characters: {', '.join(sorted(invalid_chars))}. Use standard 20 amino acids only.")

    if not sequence_input or not (1 <= mut_pos <= len(sequence_input)):
        errors.append(f"Mutation position {mut_pos} is out of range for a sequence of length {len(sequence_input)}.")

    if not mut_from:
        errors.append("Wildtype residue cannot be empty.")
    elif mut_from not in VALID_AA:
        errors.append(f"Wildtype residue '{mut_from}' is not a valid amino acid.")

    if not mut_to:
        errors.append("Mutant residue cannot be empty.")
    elif mut_to not in VALID_AA:
        errors.append(f"Mutant residue '{mut_to}' is not a valid amino acid.")

    if sequence_input and mut_from and 1 <= mut_pos <= len(sequence_input):
        if sequence_input[mut_pos - 1] != mut_from:
            errors.append(
                f"Wildtype residue '{mut_from}' does not match the sequence at position {mut_pos} "
                f"(found '{sequence_input[mut_pos - 1]}')."
            )

    if mut_from and mut_to and mut_from == mut_to:
        errors.append(f"Wildtype and mutant residues are identical ('{mut_from}'). Please choose a different mutation.")

    for err in errors:
        st.error(err)

    if not errors:
        with st.spinner("Loading ESM-2 model and running analysis… this may take a moment on first run."):
            model, alphabet, batch_converter = get_model()
            fig, delta_site, pll_delta_value, residue_importance, top5_idx = run_analysis(
                model, alphabet, batch_converter,
                sequence_input, int(mut_pos), mut_from, mut_to, REPR_LAYER
            )

        # Metrics
        col1, col2 = st.columns(2)
        col1.metric("ΔPLL (mut − wt)", f"{pll_delta_value:.4f}")
        col2.metric("Δlog P (site)", f"{delta_site:.4f}")

        # Figure
        st.pyplot(fig)
        plt.close(fig)

        # Top-5 table
        st.subheader("Top-5 Most Important Residues")
        rows = [
            {
                "Position": int(idx) + 1,
                "Residue": sequence_input[idx],
                "Importance": round(float(residue_importance[idx]), 4),
            }
            for idx in top5_idx
        ]
        st.table(pd.DataFrame(rows).set_index("Position"))
