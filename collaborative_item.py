from data_preprocessing import format_recommendations, normalize_score_map
from similarity import sanitize_similarity_metric, similarities_to_matrix


def recommend_item_based(
    user_id,
    user_event_matrix,
    event_metadata_df,
    similarity_metric="cosine",
    k=5,
):
    similarity_metric = sanitize_similarity_metric(similarity_metric)
    if user_event_matrix is None or user_event_matrix.empty or str(user_id) not in user_event_matrix.index:
        return []

    user_id = str(user_id)
    user_vector = user_event_matrix.loc[user_id]
    seen_events = {
        str(event_id): float(score)
        for event_id, score in user_vector.items()
        if float(score) > 0
    }
    if not seen_events:
        return []

    item_user_matrix = user_event_matrix.T
    scores = {}
    for seen_event_id, seen_score in seen_events.items():
        if seen_event_id not in item_user_matrix.index:
            continue
        item_vector = item_user_matrix.loc[seen_event_id].values
        similarities = similarities_to_matrix(item_vector, item_user_matrix.values, similarity_metric)
        for candidate_event_id, similarity in zip(item_user_matrix.index.astype(str), similarities):
            if candidate_event_id in seen_events or similarity <= 0:
                continue
            scores[candidate_event_id] = scores.get(candidate_event_id, 0.0) + float(similarity) * seen_score

    scores = normalize_score_map(scores)

    def explanation(event_id, row, score):
        return "Recommended because it is similar to events you joined, saved, or reviewed positively."

    def reason_tags(event_id, row, score):
        return ["Similar events", "Item collaborative"]

    return format_recommendations(
        scores, event_metadata_df, "item_collaborative", similarity_metric, k, explanation, None, reason_tags
    )
