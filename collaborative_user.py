from data_preprocessing import format_recommendations, get_user_seen_events, normalize_score_map
from similarity import sanitize_similarity_metric, similarities_to_matrix


def _positive_mean(values):
    positive_values = [float(value) for value in values if float(value) > 0]
    if not positive_values:
        return 0.0
    return sum(positive_values) / len(positive_values)


def recommend_user_based(
    user_id,
    user_event_matrix,
    interactions_df,
    event_metadata_df,
    similarity_metric="cosine",
    k=5,
    neighbor_limit=25,
):
    similarity_metric = sanitize_similarity_metric(similarity_metric)
    if user_event_matrix is None or user_event_matrix.empty or str(user_id) not in user_event_matrix.index:
        return []

    user_id = str(user_id)
    user_vector = user_event_matrix.loc[user_id].values
    similarities = similarities_to_matrix(user_vector, user_event_matrix.values, similarity_metric)
    neighbors = sorted(
        zip(user_event_matrix.index.astype(str), similarities),
        key=lambda item: item[1],
        reverse=True,
    )

    seen_events = get_user_seen_events(interactions_df, user_id)
    scores = {}
    denominators = {}
    user_mean = _positive_mean(user_vector)
    event_support = (user_event_matrix > 0).sum(axis=0).to_dict()
    used_neighbors = 0
    for neighbor_id, similarity in neighbors:
        if neighbor_id == user_id or similarity <= 0:
            continue
        used_neighbors += 1
        neighbor_values = user_event_matrix.loc[neighbor_id]
        neighbor_mean = _positive_mean(neighbor_values.values)
        for event_id, interaction_value in user_event_matrix.loc[neighbor_id].items():
            event_id = str(event_id)
            if event_id in seen_events or interaction_value <= 0:
                continue
            if similarity_metric == "pearson":
                scores[event_id] = scores.get(event_id, 0.0) + float(similarity) * (
                    float(interaction_value) - neighbor_mean
                )
                denominators[event_id] = denominators.get(event_id, 0.0) + abs(float(similarity))
            elif similarity_metric == "jaccard":
                support_penalty = max(1.0, float(event_support.get(event_id, 1)) ** 0.5)
                scores[event_id] = scores.get(event_id, 0.0) + float(similarity) / support_penalty
            else:
                scores[event_id] = scores.get(event_id, 0.0) + float(similarity) * float(interaction_value)
        if used_neighbors >= neighbor_limit:
            break

    if similarity_metric == "pearson":
        scores = {
            event_id: max(0.0, user_mean + score / max(denominators.get(event_id, 1.0), 1e-9))
            for event_id, score in scores.items()
        }

    scores = normalize_score_map(scores)

    def explanation(event_id, row, score):
        return "Recommended because users with similar interests liked this event."

    def reason_tags(event_id, row, score):
        return ["Similar users", "Collaborative filtering"]

    return format_recommendations(
        scores, event_metadata_df, "user_collaborative", similarity_metric, k, explanation, None, reason_tags
    )
