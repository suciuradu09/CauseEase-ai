import pandas as pd

from collaborative_item import recommend_item_based
from collaborative_user import recommend_user_based
from content_based import recommend_content_based
from data_preprocessing import (
    event_metadata_by_id,
    format_recommendations,
    get_user_seen_events,
    normalize_score_map,
    popularity_scores,
)
from similarity import sanitize_similarity_metric


def _recommendation_map(recommendations):
    return {item["eventId"]: float(item["score"]) for item in recommendations}


def _location_scores(user_id, event_metadata_df, user_profiles_df):
    if user_profiles_df is None or user_profiles_df.empty:
        return {}
    profiles = user_profiles_df.copy()
    profiles["user_id"] = profiles["user_id"].astype(str)
    user_profiles = profiles[profiles["user_id"] == str(user_id)]
    if user_profiles.empty:
        return {}

    city = str(user_profiles.iloc[0].get("city") or "").strip().lower()
    county = str(user_profiles.iloc[0].get("county") or "").strip().lower()
    country = str(user_profiles.iloc[0].get("country") or "").strip().lower()
    location_terms = [term for term in [city, county, country] if term]
    if not location_terms:
        return {}

    metadata = event_metadata_by_id(event_metadata_df)
    scores = {}
    for event_id, row in metadata.iterrows():
        address = str(row.get("address") or "").lower()
        scores[str(event_id)] = 1.0 if any(term in address for term in location_terms) else 0.0
    return scores


def _feedback_signal(user_id, event_metadata_df, feedback_df):
    empty = {"scores": {}, "penalties": {}, "excluded": set()}
    if feedback_df is None or feedback_df.empty or event_metadata_df is None or event_metadata_df.empty:
        return empty

    feedback = feedback_df.copy()
    required = {"user_id", "event_id", "feedback_type"}
    if not required.issubset(set(feedback.columns)):
        return empty

    feedback["user_id"] = feedback["user_id"].astype(str)
    feedback["event_id"] = feedback["event_id"].astype(str)
    user_feedback = feedback[feedback["user_id"] == str(user_id)]
    if user_feedback.empty:
        return empty

    metadata = event_metadata_by_id(event_metadata_df)
    positive_categories = {}
    negative_categories = {}
    excluded = set()

    for _, row in user_feedback.iterrows():
        event_id = str(row.get("event_id"))
        feedback_type = str(row.get("feedback_type") or "").upper()
        excluded.add(event_id)
        if event_id not in metadata.index:
            continue
        category = metadata.loc[event_id].get("category")
        if not category:
            continue
        if feedback_type == "MORE_LIKE_THIS":
            positive_categories[category] = positive_categories.get(category, 0.0) + 1.0
        elif feedback_type == "RELEVANT":
            positive_categories[category] = positive_categories.get(category, 0.0) + 0.65
        elif feedback_type == "NOT_RELEVANT":
            negative_categories[category] = negative_categories.get(category, 0.0) + 1.0

    scores = {}
    penalties = {}
    for event_id, row in metadata.iterrows():
        category = row.get("category")
        if category in positive_categories:
            scores[str(event_id)] = positive_categories[category]
        if category in negative_categories:
            penalties[str(event_id)] = negative_categories[category]

    return {
        "scores": normalize_score_map(scores),
        "penalties": normalize_score_map(penalties),
        "excluded": excluded,
    }


def recommend_hybrid(
    user_id,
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
    weights = weights or {
        "content": 0.45,
        "collaborative": 0.35,
        "location": 0.10,
        "popularity": 0.10,
        "feedback": 0.10,
    }

    event_count = max(len(event_metadata_df) if event_metadata_df is not None else 0, k)
    content_scores = _recommendation_map(
        recommend_content_based(
            user_id,
            event_features,
            interactions_df,
            event_metadata_df,
            preferences_df,
            similarity_metric,
            event_count,
        )
    )
    user_scores = _recommendation_map(
        recommend_user_based(
            user_id, user_event_matrix, interactions_df, event_metadata_df, similarity_metric, event_count
        )
    )
    item_scores = _recommendation_map(
        recommend_item_based(user_id, user_event_matrix, event_metadata_df, similarity_metric, event_count)
    )
    collaborative_scores = normalize_score_map(
        {
            event_id: max(user_scores.get(event_id, 0.0), item_scores.get(event_id, 0.0))
            for event_id in set(user_scores) | set(item_scores)
        }
    )
    location_scores = _location_scores(user_id, event_metadata_df, user_profiles_df)
    popularity = normalize_score_map(popularity_scores(event_metadata_df))
    feedback_signal = _feedback_signal(user_id, event_metadata_df, feedback_df)
    feedback_scores = feedback_signal["scores"]
    feedback_penalties = feedback_signal["penalties"]

    candidates = set(content_scores) | set(collaborative_scores) | set(location_scores) | set(popularity) | set(feedback_scores)
    seen_events = get_user_seen_events(interactions_df, user_id) | feedback_signal["excluded"]
    scores = {}
    for event_id in candidates:
        if event_id in seen_events:
            continue
        scores[event_id] = (
            weights.get("content", 0.45) * content_scores.get(event_id, 0.0)
            + weights.get("collaborative", 0.35) * collaborative_scores.get(event_id, 0.0)
            + weights.get("location", 0.10) * location_scores.get(event_id, 0.0)
            + weights.get("popularity", 0.10) * popularity.get(event_id, 0.0)
            + weights.get("feedback", 0.10) * feedback_scores.get(event_id, 0.0)
            - weights.get("feedback", 0.10) * feedback_penalties.get(event_id, 0.0)
        )

    scores = normalize_score_map(scores)

    def explanation(event_id, row, score):
        components = {
            "content": content_scores.get(event_id, 0.0),
            "collaborative": collaborative_scores.get(event_id, 0.0),
            "location": location_scores.get(event_id, 0.0),
            "popularity": popularity.get(event_id, 0.0),
            "feedback": feedback_scores.get(event_id, 0.0),
        }
        strongest = max(components, key=components.get)
        if strongest == "feedback":
            return "Recommended because your previous feedback showed interest in similar events."
        if strongest == "collaborative":
            return "Recommended because users with similar interests liked this event."
        if strongest == "location":
            return "Recommended because it is close to your location."
        if strongest == "popularity":
            return "Recommended because it combines high user ratings with strong community interest."
        return "Recommended because it combines your interests with similar event content."

    def debug(event_id, row, score):
        return {
            "contentScore": round(content_scores.get(event_id, 0.0), 4),
            "collaborativeScore": round(collaborative_scores.get(event_id, 0.0), 4),
            "locationScore": round(location_scores.get(event_id, 0.0), 4),
            "popularityScore": round(popularity.get(event_id, 0.0), 4),
            "feedbackScore": round(feedback_scores.get(event_id, 0.0), 4),
            "feedbackPenalty": round(feedback_penalties.get(event_id, 0.0), 4),
        }

    def reason_tags(event_id, row, score):
        tags = ["Hybrid score"]
        if content_scores.get(event_id, 0.0) > 0.05:
            tags.append("Content similarity")
        if collaborative_scores.get(event_id, 0.0) > 0.05:
            tags.append("Collaborative signal")
        if location_scores.get(event_id, 0.0) > 0.05:
            tags.append("Location context")
        if popularity.get(event_id, 0.0) > 0.05:
            tags.append("Popularity signal")
        if feedback_scores.get(event_id, 0.0) > 0.05:
            tags.append("Feedback signal")
        return tags

    return format_recommendations(
        scores, event_metadata_df, "hybrid", similarity_metric, k, explanation, debug, reason_tags
    )
