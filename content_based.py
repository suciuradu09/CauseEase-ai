import numpy as np
import pandas as pd

from data_preprocessing import (
    event_metadata_by_id,
    format_recommendations,
    get_user_interactions,
    get_user_seen_events,
    normalize_category,
    normalize_score_map,
    popularity_scores,
)
from similarity import similarities_to_matrix, sanitize_similarity_metric


def _user_preference_rows(preferences_df, user_id):
    if preferences_df is None or preferences_df.empty:
        return pd.DataFrame(columns=["user_id", "category", "weight"])
    preferences = preferences_df.copy()
    preferences["user_id"] = preferences["user_id"].astype(str)
    preferences["category"] = preferences["category"].apply(normalize_category)
    preferences["weight"] = pd.to_numeric(preferences["weight"], errors="coerce").fillna(1.0)
    return preferences[preferences["user_id"] == str(user_id)]


def _build_profile_vector(user_id, event_features, interactions_df, event_metadata_df, preferences_df):
    profile_parts = []
    profile_weights = []
    user_interactions = get_user_interactions(interactions_df, user_id)
    for _, interaction in user_interactions.iterrows():
        event_id = str(interaction["event_id"])
        weight = max(float(interaction.get("interaction_value") or 0.0), 0.0)
        if event_id in event_features.index and weight > 0:
            profile_parts.append(event_features.loc[event_id].values * weight)
            profile_weights.append(weight)

    metadata = event_metadata_by_id(event_metadata_df)
    for _, preference in _user_preference_rows(preferences_df, user_id).iterrows():
        category = normalize_category(preference["category"])
        weight = float(preference["weight"] or 1.0)
        matching_events = metadata[metadata["category"] == category]["event_id"].tolist()
        matching_events = [event_id for event_id in matching_events if event_id in event_features.index]
        if matching_events:
            profile_parts.append(event_features.loc[matching_events].mean(axis=0).values * weight)
            profile_weights.append(weight)

    if not profile_parts:
        return None
    return np.sum(profile_parts, axis=0) / max(sum(profile_weights), 1.0)


def recommend_content_based(
    user_id,
    event_features,
    interactions_df,
    event_metadata_df,
    preferences_df,
    similarity_metric="cosine",
    k=5,
):
    similarity_metric = sanitize_similarity_metric(similarity_metric)
    if event_features is None or event_features.empty:
        return []

    seen_events = get_user_seen_events(interactions_df, user_id)
    metadata = event_metadata_by_id(event_metadata_df)
    profile_vector = _build_profile_vector(
        user_id, event_features, interactions_df, event_metadata_df, preferences_df
    )

    if profile_vector is None:
        scores = popularity_scores(event_metadata_df)
    else:
        similarities = similarities_to_matrix(profile_vector, event_features.values, similarity_metric)
        scores = {
            str(event_id): max(float(score), 0.0)
            for event_id, score in zip(event_features.index, similarities)
        }
        scores = normalize_score_map(scores)

    scores = {event_id: score for event_id, score in scores.items() if event_id not in seen_events}

    preference_categories = set(_user_preference_rows(preferences_df, user_id)["category"].tolist())
    user_categories = set()
    for event_id in seen_events:
        if event_id in metadata.index:
            user_categories.add(metadata.loc[event_id]["category"])

    def explanation(event_id, row, score):
        category = row["category"] if row is not None and "category" in row else "your interests"
        if category in preference_categories:
            return "Recommended because it matches your preferred categories."
        if category in user_categories:
            return f"Recommended because you joined or saved similar {str(category).replace('_', ' ').lower()} events."
        return "Recommended because its content is similar to events and interests in your profile."

    def reason_tags(event_id, row, score):
        category = row["category"] if row is not None and "category" in row else None
        tags = ["Content similarity"]
        if category in preference_categories:
            tags.append("Preference match")
        if category in user_categories:
            tags.append("Category match")
        return tags

    return format_recommendations(
        scores, event_metadata_df, "content_based", similarity_metric, k, explanation, None, reason_tags
    )
