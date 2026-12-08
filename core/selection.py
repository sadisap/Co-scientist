
def select_diverse(hypotheses, similarities, count=2, threshold=0.8):
    ranked = sorted(
        hypotheses,
        key=lambda h: h.elo_rating,
        reverse=True,
    )

    scores = {
        frozenset([p.hypothesis_a_id, p.hypothesis_b_id]):
        p.similarity_score
        for p in similarities
    }

    selected = []
    skipped = []

    for h in ranked:
        redundant = any(
            scores.get(frozenset([h.id, s.id]), 0) >= threshold
            for s in selected
        )

        if redundant:
            skipped.append(h)
        else:
            selected.append(h)

        if len(selected) == count:
            break

    # Fallback if too few diverse candidates exist.
    selected.extend(skipped[:max(0, count - len(selected))])

    print("[Selection] Selected:", [h.id for h in selected])
    print("[Selection] Redundant:", [h.id for h in skipped])

    return selected
