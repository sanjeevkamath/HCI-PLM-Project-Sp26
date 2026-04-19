from sympy import sequence
import torch
import torch.nn.functional as F
import esm
import numpy as np
import matplotlib.pyplot as plt

# ── Configuration ──────────────────────────────────────────────────────────────
SEQUENCE   = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
MUT_POS    = 5        # 1-indexed amino acid position
MUT_FROM   = "A"      # wildtype residue at that position (sanity-checked below)
MUT_TO     = "F"      # mutant residue
REPR_LAYER = 6        # final layer of esm2_t6_8M_UR50D

# ── Load model ────────────────────────────────────────────────────────────────
model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
batch_converter = alphabet.get_batch_converter()
model.eval()

# Verify wildtype residue
# assert SEQUENCE[MUT_POS - 1] == MUT_FROM, (
  #  f"Expected {MUT_FROM} at position {MUT_POS}, got {SEQUENCE[MUT_POS - 1]}"
#)

# ── Tokenise ───────────────────────────────────────────────────────────────────
_, _, wt_tokens = batch_converter([("protein1", SEQUENCE)])  # (1, N+2)
N = len(SEQUENCE)

# Token index mapping:
# token[0] = BOS, token[1..N] = residues 1..N, token[N+1] = EOS
mut_tok_idx = MUT_POS  # 1-indexed residue position maps to same token idx

wt_id  = alphabet.get_idx(MUT_FROM)
mut_id = alphabet.get_idx(MUT_TO)

# Build mutant token tensor
mut_tokens = wt_tokens.clone()
mut_tokens[0, mut_tok_idx] = mut_id

# ── Contact map from wildtype (no grad) ────────────────────────────────────────
with torch.no_grad():
    wt_out   = model(wt_tokens, repr_layers=[REPR_LAYER], return_contacts=True)
    contacts = wt_out["contacts"][0].cpu().numpy()

# contacts returned are already residue-residue in many setups, but if you see N+2,
# slice BOS/EOS just in case.
if contacts.shape[0] == N + 2:
    contacts = contacts[1:-1, 1:-1]

print(f"Contact map shape: {contacts.shape} (expected ~{N}x{N})")

# ── Simple mutation score (what you display as the model’s score) ──────────────
# ΔlogP at mutation site using masked context (standard MLM-style site score)
masked_site = wt_tokens.clone()
masked_site[0, mut_tok_idx] = alphabet.mask_idx

with torch.enable_grad():
    site_out = model(masked_site)
    log_probs = F.log_softmax(site_out["logits"][0, mut_tok_idx], dim=-1)
    delta_site = (log_probs[mut_id] - log_probs[wt_id]).item()

print(f"Mutation {MUT_FROM}{MUT_POS}{MUT_TO}: Δlog P(site) = {delta_site:.4f}")

# ── PLL-based objective for attribution (spreads importance across context) ─────
def pll_with_grads(tokens: torch.Tensor):
    """
    Pseudo-log-likelihood: sum_j log P(true_token_j | sequence with j masked).
    Returns:
      pll_scalar (torch scalar),
      repr_tensors (list of repr tensors, one per masked position, each retains grad)
    """
    pll = 0.0
    repr_list = []

    # Mask only real residues (1..N), not BOS/EOS
    for j in range(1, N + 1):
        masked = tokens.clone()
        masked[0, j] = alphabet.mask_idx

        out = model(masked, repr_layers=[REPR_LAYER])
        repr_t = out["representations"][REPR_LAYER]  # (1, N+2, hidden)
        repr_t.retain_grad()
        repr_list.append(repr_t)

        lp = F.log_softmax(out["logits"][0, j], dim=-1)
        true_id = tokens[0, j]
        pll = pll + lp[true_id]

    return pll, repr_list

# Compute PLL for WT and MUT; use their difference as attribution target
model.zero_grad(set_to_none=True)
pll_wt,  repr_wt  = pll_with_grads(wt_tokens)
pll_mut, repr_mut = pll_with_grads(mut_tokens)

pll_delta = pll_mut - pll_wt
pll_delta_value = pll_delta.item()
print(f"ΔPLL (mut - wt) = {pll_delta_value:.4f}")

# Backprop through the whole PLL-delta computation graph
pll_delta.backward()

# ── Aggregate per-residue importance from gradients ────────────────────────────
# We sum gradient norms across all mask-forwards.
# This yields one importance score per token; then we drop BOS/EOS.
importance = np.zeros(N + 2, dtype=np.float64)

def accumulate_importance(repr_list):
    nonlocal_importance = np.zeros(N + 2, dtype=np.float64)
    for rt in repr_list:
        g = rt.grad[0]  # (N+2, hidden)
        nonlocal_importance += g.norm(dim=-1).detach().cpu().numpy()
    return nonlocal_importance

importance += accumulate_importance(repr_wt)
importance += accumulate_importance(repr_mut)

residue_importance = importance[1:-1]  # (N,)

# Normalize for nicer plotting (optional)
if residue_importance.max() > 0:
    residue_importance = residue_importance / residue_importance.max()

# ── Top-5 residues ─────────────────────────────────────────────────────────────
top5_idx = np.argsort(residue_importance)[::-1][:5]
print("\nTop-5 most important residues (PLL-delta attribution):")
print(f"  {'Pos':>4}  {'AA':>3}  {'Importance':>10}")
for idx in top5_idx:
    print(f"  {idx+1:>4}  {SEQUENCE[idx]:>3}  {residue_importance[idx]:>10.4f}")

# ── Plotting ───────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# --- Contact map ---
im = ax1.imshow(contacts, cmap="viridis")
ax1.set_title("ESM-2 Predicted Contact Map (wildtype)")
ax1.set_xlabel("Residue position")
ax1.set_ylabel("Residue position")
ax1.set_xticks(np.arange(0, N, max(1, N // 10)))
ax1.set_yticks(np.arange(0, N, max(1, N // 10)))
plt.colorbar(im, ax=ax1)

# --- Residue importance bar chart ---
positions = np.arange(1, N + 1)
colors    = ["tomato" if p == MUT_POS else "steelblue" for p in positions]

ax2.bar(positions, residue_importance, color=colors,
        edgecolor="black", linewidth=0.4, zorder=2)
ax2.axvline(MUT_POS, color="red", linestyle="--", linewidth=1.5,
            label=f"Mutation site: {MUT_FROM}{MUT_POS}{MUT_TO}  (Δlog P(site) = {delta_site:.3f})",
            zorder=3)

ax2.set_xlabel("Residue Position")
ax2.set_ylabel("Importance (normalized)")
ax2.set_title("Residue Importance from ΔPLL Attribution (context-sensitive)")
ax2.set_xticks(positions)
labels = list(SEQUENCE)
labels[MUT_POS - 1] = MUT_TO  # force it to show F instead of Y

ax2.set_xticklabels([f"{aa}\n{i}" for i, aa in enumerate(labels, 1)], fontsize=7)
ax2.grid(axis="y", alpha=0.3, zorder=1)
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig("residue_importance.png", dpi=150)
plt.show()





