import matplotlib
matplotlib.use("Agg")

import torch
import torch.nn.functional as F
import esm
import numpy as np
import matplotlib.pyplot as plt

# ── Configuration ──────────────────────────────────────────────────────────────
SEQUENCE   = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
MUT_POS    = 5        # 1-indexed amino acid position
MUT_FROM   = "Y"      # wildtype residue at that position (sanity-checked below)
MUT_TO     = "F"      # mutant residue
REPR_LAYER = 6        # final layer of esm2_t6_8M_UR50D


def load_model():
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    return model, alphabet, batch_converter


def run_analysis(model, alphabet, batch_converter, sequence, mut_pos, mut_from, mut_to, repr_layer=6):
    """
    Run ESM-2 contact map + PLL-delta attribution analysis.

    Returns:
        fig                  - matplotlib Figure (1x2 side-by-side)
        delta_site           - float: Δlog P at mutation site
        pll_delta_value      - float: ΔPLL (mut - wt)
        residue_importance   - np.ndarray (N,): normalized per-residue importance
        top5_idx             - np.ndarray (5,): 0-indexed positions of top-5 residues
    """
    # Verify wildtype residue
    assert sequence[mut_pos - 1] == mut_from, (
        f"Expected {mut_from} at position {mut_pos}, got {sequence[mut_pos - 1]}"
    )

    N = len(sequence)

    # ── Tokenise ───────────────────────────────────────────────────────────────
    _, _, wt_tokens = batch_converter([("protein1", sequence)])  # (1, N+2)

    # Token index mapping:
    # token[0] = BOS, token[1..N] = residues 1..N, token[N+1] = EOS
    mut_tok_idx = mut_pos  # 1-indexed residue position maps to same token idx

    wt_id  = alphabet.get_idx(mut_from)
    mut_id = alphabet.get_idx(mut_to)

    # Build mutant token tensor
    mut_tokens = wt_tokens.clone()
    mut_tokens[0, mut_tok_idx] = mut_id

    # ── Contact map from wildtype (no grad) ────────────────────────────────────
    with torch.no_grad():
        wt_out   = model(wt_tokens, repr_layers=[repr_layer], return_contacts=True)
        contacts = wt_out["contacts"][0].cpu().numpy()

    if contacts.shape[0] == N + 2:
        contacts = contacts[1:-1, 1:-1]

    # ── Simple mutation score ──────────────────────────────────────────────────
    masked_site = wt_tokens.clone()
    masked_site[0, mut_tok_idx] = alphabet.mask_idx

    with torch.enable_grad():
        site_out = model(masked_site)
        log_probs = F.log_softmax(site_out["logits"][0, mut_tok_idx], dim=-1)
        delta_site = (log_probs[mut_id] - log_probs[wt_id]).item()

    # ── PLL-based objective for attribution ────────────────────────────────────
    def pll_with_grads(tokens):
        pll = 0.0
        repr_list = []

        for j in range(1, N + 1):
            masked = tokens.clone()
            masked[0, j] = alphabet.mask_idx

            out = model(masked, repr_layers=[repr_layer])
            repr_t = out["representations"][repr_layer]  # (1, N+2, hidden)
            repr_t.retain_grad()
            repr_list.append(repr_t)

            lp = F.log_softmax(out["logits"][0, j], dim=-1)
            true_id = tokens[0, j]
            pll = pll + lp[true_id]

        return pll, repr_list

    model.zero_grad(set_to_none=True)
    pll_wt,  repr_wt  = pll_with_grads(wt_tokens)
    pll_mut, repr_mut = pll_with_grads(mut_tokens)

    pll_delta = pll_mut - pll_wt
    pll_delta_value = pll_delta.item()

    pll_delta.backward()

    # ── Aggregate per-residue importance ───────────────────────────────────────
    importance = np.zeros(N + 2, dtype=np.float64)

    def accumulate_importance(repr_list):
        result = np.zeros(N + 2, dtype=np.float64)
        for rt in repr_list:
            g = rt.grad[0]  # (N+2, hidden)
            result += g.norm(dim=-1).detach().cpu().numpy()
        return result

    importance += accumulate_importance(repr_wt)
    importance += accumulate_importance(repr_mut)

    residue_importance = importance[1:-1]  # (N,)

    if residue_importance.max() > 0:
        residue_importance = residue_importance / residue_importance.max()

    top5_idx = np.argsort(residue_importance)[::-1][:5]

    # ── Plotting (side-by-side) ────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    # Contact map
    im = ax1.imshow(contacts, cmap="viridis")
    ax1.set_title("ESM-2 Predicted Contact Map (wildtype)")
    ax1.set_xlabel("Residue position")
    ax1.set_ylabel("Residue position")
    ax1.set_xticks(np.arange(0, N, max(1, N // 10)))
    ax1.set_yticks(np.arange(0, N, max(1, N // 10)))
    plt.colorbar(im, ax=ax1)

    # Residue importance bar chart
    positions = np.arange(1, N + 1)
    colors    = ["tomato" if p == mut_pos else "steelblue" for p in positions]

    ax2.bar(positions, residue_importance, color=colors,
            edgecolor="black", linewidth=0.4, zorder=2)
    ax2.axvline(mut_pos, color="red", linestyle="--", linewidth=1.5,
                label=f"Mutation site: {mut_from}{mut_pos}{mut_to}  (Δlog P(site) = {delta_site:.3f})",
                zorder=3)

    ax2.set_xlabel("Residue Position")
    ax2.set_ylabel("Importance (normalized)")
    ax2.set_title("Residue Importance from ΔPLL Attribution (context-sensitive)")
    ax2.set_xticks(positions)
    ax2.set_xticklabels([f"{aa}\n{i}" for i, aa in enumerate(sequence, 1)], fontsize=7)
    ax2.grid(axis="y", alpha=0.3, zorder=1)
    ax2.legend(fontsize=9)

    plt.tight_layout()

    return fig, delta_site, pll_delta_value, residue_importance, top5_idx


if __name__ == "__main__":
    model, alphabet, batch_converter = load_model()

    print(f"Running analysis: {MUT_FROM}{MUT_POS}{MUT_TO} on sequence of length {len(SEQUENCE)}")

    fig, delta_site, pll_delta_value, residue_importance, top5_idx = run_analysis(
        model, alphabet, batch_converter,
        SEQUENCE, MUT_POS, MUT_FROM, MUT_TO, REPR_LAYER
    )

    print(f"Mutation {MUT_FROM}{MUT_POS}{MUT_TO}: Δlog P(site) = {delta_site:.4f}")
    print(f"ΔPLL (mut - wt) = {pll_delta_value:.4f}")

    print("\nTop-5 most important residues (PLL-delta attribution):")
    print(f"  {'Pos':>4}  {'AA':>3}  {'Importance':>10}")
    for idx in top5_idx:
        print(f"  {idx+1:>4}  {SEQUENCE[idx]:>3}  {residue_importance[idx]:>10.4f}")

    fig.savefig("residue_importance.png", dpi=150)
    plt.show()
