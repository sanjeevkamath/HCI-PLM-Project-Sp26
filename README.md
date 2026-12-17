# Protein Mutation Analyzer

A Streamlit app that visualizes the predicted effect of a single point mutation on a protein sequence using ESM-2, a protein language model.

Given a sequence and a substitution, the app scores how plausible the model finds the mutation and shows which residues the effect is routed through.

## What it computes

**Δlog P (site)** masks the mutated position and compares the model's log-probability of the mutant residue against the wildtype. A fast check on whether the substitution is tolerated at that position.

**ΔPLL (mutant − wildtype)** computes the pseudo-log-likelihood of each full sequence by masking every position in turn and summing the log-probability of the true token. The difference between the two sequences acts as a whole-sequence fitness-style score.

**Residue importance** backpropagates ΔPLL into the layer-6 hidden representations and takes the gradient norm at each position, normalized to the maximum. The result is a per-residue attribution showing which parts of the sequence carry the mutation's effect, reported as a bar chart and a top-5 table.

**Contact map** renders ESM-2's predicted residue-residue contacts for the wildtype sequence alongside the importance scores, so structural context sits next to the attribution.

## Model

Uses `esm2_t6_8M_UR50D`, the 8M-parameter ESM-2 checkpoint, loaded through `fair-esm`. The model is cached across runs with `@st.cache_resource`, so only the first analysis pays the load cost.

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface. Input controls, validation, metrics, figure, and top-5 table. |
| `esm_test.py` | Model loading, analysis, and plotting. Runnable standalone as a CLI script. |
| `main.py` | Unused scaffold from project init. |
| `residue_importance.png` | Example output for an A5Y mutation on the default sequence. |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the app:

```bash
streamlit run app.py
```

Set the sequence, mutation position, wildtype residue, and mutant residue in the sidebar, then click **Create Visualization**. The wildtype residue auto-populates from the sequence at the selected position.

Run the analysis directly without the interface:

```bash
python esm_test.py
```

This uses the sequence and mutation defined at the top of `esm_test.py` and writes `residue_importance.png`.

## Input validation

The app rejects empty sequences, characters outside the standard 20 amino acids, mutation positions outside the sequence, a wildtype residue that does not match the sequence at the given position, and substitutions where the wildtype and mutant residues are identical.

## Performance note

The attribution step runs one forward pass per residue, twice per analysis, with gradients enabled. Runtime grows linearly with sequence length and becomes noticeable beyond a few dozen residues.
