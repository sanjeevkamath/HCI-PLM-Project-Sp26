import numpy as np


def generate_explanation(sequence, mut_pos, mut_from, mut_to, result, mode):
    mutation_text = f"Mutation: {mut_from} → {mut_to} at position {mut_pos} ({mut_from}{mut_pos}{mut_to})"

    if mode == "heatmap":
        contacts = result.get("contacts", [])
        contact_arr = np.array(contacts) if contacts else np.array([[]])

        mut_index = mut_pos - 1
        base_text = (
            "The model predicts how a mutation may affect protein stability. "
            "This heatmap shows the change in interactions between residues after introducing the mutation. "
            "Red regions indicate increased interactions, while blue regions indicate decreased interactions "
            "compared to the original protein. "
        )

        # Guard against empty or malformed contact arrays
        if contact_arr.size == 0 or mut_index >= contact_arr.shape[0]:
            return base_text + f"Focus on residue position {mut_pos}. {mutation_text}."

        abs_diff = np.abs(contact_arr)
        total_change = abs_diff.sum()

        # Change concentrated on the mutated residue's row/column
        mut_row_col_change = abs_diff[mut_index, :].sum() + abs_diff[:, mut_index].sum()
        local_fraction = mut_row_col_change / total_change if total_change > 0 else 0

        # Overall magnitude relative to sequence length
        mean_change = abs_diff.mean()

        if mean_change < 0.01:
            return (
                base_text
                + f"Focus on residue position {mut_pos}. The mutation produces only small changes in "
                "interaction patterns across the sequence, suggesting that the overall interaction "
                f"structure is largely preserved. {mutation_text}."
            )

        if local_fraction > 0.25:
            return (
                base_text
                + f"Focus on residue position {mut_pos}. The mutation's effect is concentrated around "
                "the mutated site, where its interactions with nearby residues have been most strongly "
                f"altered. {mutation_text}."
            )

        return (
            base_text
            + f"Focus on residue position {mut_pos}, but also observe changes elsewhere in the sequence. "
            "The mutation alters interaction patterns broadly rather than only at the mutation site, "
            "which may indicate a more distributed effect on protein stability. "
            f"{mutation_text}."
        )

    if mode == "importance":
        importance = result.get("importance", [])
        top5 = result.get("top5", [])

        mut_index = mut_pos - 1
        mut_score = None
        if 0 <= mut_index < len(importance):
            mut_score = importance[mut_index]

        is_top = mut_index in top5

        if is_top and mut_score is not None:
            return (
                "The model predicts how a mutation may affect protein stability. "
                "This bar chart shows how important each residue is to the model's prediction. "
                "Higher bars indicate positions with greater influence on the prediction. "
                f"Focus on position {mut_pos}, which is one of the most important residues in this sequence "
                f"(importance score: {mut_score:.3f}). "
                "Mutations at highly important positions are more likely to disrupt stability. "
                f"{mutation_text}."
            )

        if mut_score is not None:
            return (
                "The model predicts how a mutation may affect protein stability. "
                "This bar chart shows how important each residue is to the model's prediction. "
                "Higher bars indicate greater influence on the prediction. "
                f"Focus on position {mut_pos}. In this result, the mutated residue has moderate or lower importance "
                f"(importance score: {mut_score:.3f}), meaning other residues may contribute more strongly to the prediction. "
                f"{mutation_text}."
            )

        return (
            "The model predicts how a mutation may affect protein stability. "
            "This bar chart shows how important each residue is to the model's prediction. "
            "Higher bars indicate greater influence on the prediction. "
            f"Focus on position {mut_pos} and compare it to the rest of the sequence. "
            f"{mutation_text}."
        )

    return "No explanation available."