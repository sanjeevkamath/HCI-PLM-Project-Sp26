import torch
import torch.nn.functional as F
import esm
import numpy as np

model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
batch_converter = alphabet.get_batch_converter()
model.eval()

REPR_LAYER = 6


def run_model(sequence, mut_pos, mut_from, mut_to):
    _, _, wt_tokens = batch_converter([("protein", sequence)])
    N = len(sequence)

    mut_tok_idx = mut_pos
    wt_id = alphabet.get_idx(mut_from)
    mut_id = alphabet.get_idx(mut_to)

    mut_tokens = wt_tokens.clone()
    mut_tokens[0, mut_tok_idx] = mut_id

    # --- Contact maps: WT + MUT ---
    with torch.no_grad():
        wt_out = model(wt_tokens, repr_layers=[REPR_LAYER], return_contacts=True)
        mut_out = model(mut_tokens, repr_layers=[REPR_LAYER], return_contacts=True)

        wt_contacts = wt_out["contacts"][0].cpu().numpy()
        mut_contacts = mut_out["contacts"][0].cpu().numpy()

    if wt_contacts.shape[0] == N + 2:
        wt_contacts = wt_contacts[1:-1, 1:-1]

    if mut_contacts.shape[0] == N + 2:
        mut_contacts = mut_contacts[1:-1, 1:-1]

    contact_diff = mut_contacts - wt_contacts

    # --- Mutation score ---
    masked_site = wt_tokens.clone()
    masked_site[0, mut_tok_idx] = alphabet.mask_idx

    with torch.enable_grad():
        site_out = model(masked_site)
        log_probs = F.log_softmax(site_out["logits"][0, mut_tok_idx], dim=-1)
        delta_site = (log_probs[mut_id] - log_probs[wt_id]).item()

    # --- Importance ---
    def pll_with_grads(tokens):
        pll = 0.0
        repr_list = []

        for j in range(1, N + 1):
            masked = tokens.clone()
            masked[0, j] = alphabet.mask_idx

            out = model(masked, repr_layers=[REPR_LAYER])
            repr_t = out["representations"][REPR_LAYER]
            repr_t.retain_grad()
            repr_list.append(repr_t)

            lp = F.log_softmax(out["logits"][0, j], dim=-1)
            true_id = tokens[0, j]
            pll += lp[true_id]

        return pll, repr_list

    model.zero_grad(set_to_none=True)
    pll_wt, repr_wt = pll_with_grads(wt_tokens)
    pll_mut, repr_mut = pll_with_grads(mut_tokens)

    pll_delta = pll_mut - pll_wt
    pll_delta.backward()

    importance = np.zeros(N + 2)

    def accumulate(reprs):
        out = np.zeros(N + 2)
        for rt in reprs:
            g = rt.grad[0]
            out += g.norm(dim=-1).detach().cpu().numpy()
        return out

    importance += accumulate(repr_wt)
    importance += accumulate(repr_mut)

    residue_importance = importance[1:-1]

    if residue_importance.max() > 0:
        residue_importance = residue_importance / residue_importance.max()

    top5_idx = np.argsort(residue_importance)[::-1][:5]

    return {
        "contacts": contact_diff.tolist(),     # mutation difference map
        "wt_contacts": wt_contacts.tolist(),
        "mut_contacts": mut_contacts.tolist(),
        "importance": residue_importance.tolist(),
        "top5": top5_idx.tolist(),
        "delta": delta_site,
    }