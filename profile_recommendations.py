from content_based import _build_profile_vector, _user_preference_rows
from data_preprocessing import (
    event_metadata_by_id,
    format_recommendations,
    get_user_seen_events,
    normalize_score_map,
    popularity_scores,
)
from hybrid import recommend_hybrid
from similarity import sanitize_similarity_metric, similarities_to_matrix


def recommend_from_profile_context(
    user_id,
    profile_user_id,
    event_features,
    user_event_matrix,
    interactions_df,
    event_metadata_df,
    preferences_df,
    user_profiles_df,
    similarity_metric="cosine",
    k=5,
    weights=None,
    feedback_df=None,
):
    similarity_metric = sanitize_similarity_metric(similarity_metric)
    metadata = event_metadata_by_id(event_metadata_df)
    if metadata.empty:
        return []

    viewer_seen_events = get_user_seen_events(interactions_df, user_id)
    profile_seen_events = get_user_seen_events(interactions_df, profile_user_id)

    profile_vector = _build_profile_vector(
        profile_user_id,
        event_features,
        interactions_df,
        event_metadata_df,
        preferences_df,
    )
    profile_content_scores = {}
    if profile_vector is not None and event_features is not None and not event_features.empty:
        similarities = similarities_to_matrix(profile_vector, event_features.values, similarity_metric)
        profile_content_scores = {
            str(event_id): max(float(score), 0.0)
            for event_id, score in zip(event_features.index, similarities)
        }
        profile_content_scores = normalize_score_map(profile_content_scores)

    event_count = max(len(event_metadata_df) if event_metadata_df is not None else 0, k)
    viewer_scores = {
        item["eventId"]: float(item["score"])
        for item in recommend_hybrid(
            user_id,
            event_features,
            user_event_matrix,
            interactions_df,
            event_metadata_df,
            preferences_df,
            user_profiles_df,
            similarity_metric,
            event_count,
            weights,
            feedback_df=feedback_df,
        )
    }

    profile_categories = set()
    for event_id in profile_seen_events:
        if event_id in metadata.index:
            profile_categories.add(metadata.loc[event_id]["category"])
    profile_categories.update(_user_preference_rows(preferences_df, profile_user_id)["category"].tolist())

    viewer_categories = set(_user_preference_rows(preferences_df, user_id)["category"].tolist())
    common_categories = profile_categories.intersection(viewer_categories)
    popularity = normalize_score_map(popularity_scores(event_metadata_df))

    candidates = set(profile_content_scores) | set(viewer_scores) | set(popularity)
    scores = {}
    for event_id in candidates:
        if event_id in viewer_seen_events:
            continue
        category = metadata.loc[event_id]["category"] if event_id in metadata.index else None
        profile_bonus = 0.10 if category in profile_categories else 0.0
        shared_bonus = 0.15 if category in common_categories else 0.0
        scores[event_id] = min(
            1.0,
            0.45 * profile_content_scores.get(event_id, 0.0)
            + 0.35 * viewer_scores.get(event_id, 0.0)
            + 0.10 * popularity.get(event_id, 0.0)
            + profile_bonus
            + shared_bonus,
        )

    scores = normalize_score_map(scores)

    def explanation(event_id, row, score):
        category = row["category"] if row is not None and "category" in row else None
        if category in common_categories:
            return "Recommended because you and this user have similar interests."
        if category in profile_categories:
            return "Recommended because this profile is active in similar causes."
        if event_id in profile_seen_events:
            return "Recommended based on events this user engaged with."
        return "Recommended because it connects this profile's activity with your interests."

    def debug(event_id, row, score):
        return {
            "profileContentScore": round(profile_content_scores.get(event_id, 0.0), 4),
            "viewerHybridScore": round(viewer_scores.get(event_id, 0.0), 4),
            "popularityScore": round(popularity.get(event_id, 0.0), 4),
        }

    recommendations = format_recommendations(
        scores,
        event_metadata_df,
        "hybrid",
        similarity_metric,
        k,
        explanation,
        debug,
    )
    for recommendation in recommendations:
        event_id = recommendation["eventId"]
        row = metadata.loc[event_id] if event_id in metadata.index else None
        reason_tags = ["Profile activity"]
        if row is not None:
            category = str(row.get("category") or "").replace("_", " ").title()
            if category:
                reason_tags.append(category)
        if row is not None and row.get("category") in common_categories:
            reason_tags.append("Shared interest")
        recommendation["reasonTags"] = reason_tags
    return recommendations
