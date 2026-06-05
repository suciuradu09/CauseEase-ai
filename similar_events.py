from data_preprocessing import event_metadata_by_id, normalize_score_map
from similarity import sanitize_similarity_metric, similarities_to_matrix


def recommend_similar_events(
    event_id,
    event_features,
    user_event_matrix,
    event_metadata_df,
    similarity_metric="cosine",
    k=5,
):
    event_id = str(event_id)
    similarity_metric = sanitize_similarity_metric(similarity_metric)
    if event_metadata_df is None or event_metadata_df.empty:
        return []

    content_scores = {}
    if event_features is not None and not event_features.empty and event_id in event_features.index:
        event_vector = event_features.loc[event_id].values
        similarities = similarities_to_matrix(event_vector, event_features.values, similarity_metric)
        content_scores = {
            str(candidate_id): max(float(score), 0.0)
            for candidate_id, score in zip(event_features.index, similarities)
            if str(candidate_id) != event_id
        }

    item_scores = {}
    if (
        user_event_matrix is not None
        and not user_event_matrix.empty
        and event_id in user_event_matrix.columns.astype(str).tolist()
    ):
        item_user_matrix = user_event_matrix.T
        event_vector = item_user_matrix.loc[event_id].values
        similarities = similarities_to_matrix(event_vector, item_user_matrix.values, similarity_metric)
        item_scores = {
            str(candidate_id): max(float(score), 0.0)
            for candidate_id, score in zip(item_user_matrix.index.astype(str), similarities)
            if str(candidate_id) != event_id
        }

    content_scores = normalize_score_map(content_scores)
    item_scores = normalize_score_map(item_scores)
    metadata = event_metadata_by_id(event_metadata_df)
    base_category = metadata.loc[event_id]["category"] if event_id in metadata.index else None

    candidates = set(content_scores) | set(item_scores)
    if not candidates and base_category:
        candidates = set(metadata[metadata["category"] == base_category]["event_id"].astype(str).tolist())

    scores = {}
    for candidate_id in candidates:
        if candidate_id == event_id:
            continue
        same_category_bonus = (
            0.15
            if base_category
            and candidate_id in metadata.index
            and metadata.loc[candidate_id]["category"] == base_category
            else 0.0
        )
        scores[candidate_id] = min(
            1.0,
            0.60 * item_scores.get(candidate_id, 0.0)
            + 0.35 * content_scores.get(candidate_id, 0.0)
            + same_category_bonus,
        )

    recommendations = []
    for candidate_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        if len(recommendations) >= k:
            break
        if score <= 0:
            continue
        row = metadata.loc[candidate_id] if candidate_id in metadata.index else None
        category = row["category"] if row is not None and "category" in row else None
        reason_tags = ["Similar event"]
        if base_category and category == base_category:
            reason_tags.append(str(category).replace("_", " ").title())
        if item_scores.get(candidate_id, 0.0) > 0:
            reason_tags.append("Liked by similar participants")
        if content_scores.get(candidate_id, 0.0) > 0:
            reason_tags.append("Similar details")
        recommendations.append(
            {
                "eventId": candidate_id,
                "score": round(float(score), 4),
                "method": "item_collaborative",
                "similarityMetric": similarity_metric,
                "explanation": "Recommended because it is similar to the event you are viewing.",
                "reasonTags": reason_tags,
            }
        )
    return recommendations
