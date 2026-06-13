import math
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler


EVENT_TYPE_NAMES = [
    "CHARITY_RUN",
    "FUNDRAISING_DINNER",
    "VOLUNTEERING",
    "WORKSHOP",
    "CHARITY_CONCERT",
    "EDUCATIONAL_SEMINAR",
    "ENVIRONMENTAL_CLEANUP",
    "HEALTH_AWARENESS",
    "ART_EXHIBITION",
    "SPORTS_EVENT",
    "COMMUNITY_MEETING",
    "SOCIAL_GATHERING",
    "BOOK_FAIR",
    "CULTURAL_FESTIVAL",
    "ANIMAL_CARE",
    "OTHER",
]

CATEGORY_ALIASES = {
    "EDUCATION": "EDUCATIONAL_SEMINAR",
    "HEALTH": "HEALTH_AWARENESS",
    "ENVIRONMENT": "ENVIRONMENTAL_CLEANUP",
    "ENVIROMENTAL_CLEANUP": "ENVIRONMENTAL_CLEANUP",
    "CHILDREN": "SOCIAL_GATHERING",
    "ANIMALS": "ANIMAL_CARE",
    "SOCIAL_SUPPORT": "SOCIAL_GATHERING",
    "DONATIONS": "FUNDRAISING_DINNER",
    "FUNDRAISING": "FUNDRAISING_DINNER",
    "COMMUNITY_EVENTS": "COMMUNITY_MEETING",
    "COMMUNITY_MEEETING": "COMMUNITY_MEETING",
    "COLTURAL_FESTIVAL": "CULTURAL_FESTIVAL",
    "ELDERLY_CARE": "SOCIAL_GATHERING",
    "FOOD_DONATION": "SOCIAL_GATHERING",
    "BLOOD_DONATION": "HEALTH_AWARENESS",
    "DISABILITY_SUPPORT": "SPORTS_EVENT",
    "HOMELESS_SUPPORT": "SOCIAL_GATHERING",
}


def normalize_category(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "OTHER"
    text = str(value).strip()
    if not text:
        return "OTHER"
    if text.isdigit():
        index = int(text)
        if 0 <= index < len(EVENT_TYPE_NAMES):
            return EVENT_TYPE_NAMES[index]
    normalized = text.upper().replace("-", "_").replace(" ", "_")
    return CATEGORY_ALIASES.get(normalized, normalized)


def ensure_columns(dataframe, columns):
    dataframe = dataframe.copy() if dataframe is not None else pd.DataFrame()
    for column in columns:
        if column not in dataframe.columns:
            dataframe[column] = None
    return dataframe[columns]


def build_interaction_matrix(interactions_df):
    interactions_df = ensure_columns(
        interactions_df, ["user_id", "event_id", "interaction_value", "interaction_type", "rating"]
    )
    if interactions_df.empty:
        return pd.DataFrame()

    interactions_df["user_id"] = interactions_df["user_id"].astype(str)
    interactions_df["event_id"] = interactions_df["event_id"].astype(str)
    interactions_df["interaction_value"] = pd.to_numeric(
        interactions_df["interaction_value"], errors="coerce"
    ).fillna(0.0)

    grouped = interactions_df.groupby(["user_id", "event_id"], as_index=False).agg(
        {"interaction_value": "sum"}
    )
    return grouped.pivot(index="user_id", columns="event_id", values="interaction_value").fillna(0.0)


def build_event_features(event_metadata_df):
    metadata = ensure_columns(
        event_metadata_df,
        [
            "event_id",
            "name",
            "description",
            "address",
            "category",
            "organization",
            "participants",
            "avg_rating",
            "review_count",
            "registration_count",
            "favorite_count",
        ],
    )
    if metadata.empty:
        return pd.DataFrame()

    metadata["event_id"] = metadata["event_id"].astype(str)
    metadata["category"] = metadata["category"].apply(normalize_category)
    for column in ["name", "description", "address", "organization"]:
        metadata[column] = metadata[column].fillna("").astype(str)

    text = (
        metadata["category"]
        + " "
        + metadata["name"]
        + " "
        + metadata["description"]
        + " "
        + metadata["address"]
        + " "
        + metadata["organization"]
    )
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=120)
        text_matrix = vectorizer.fit_transform(text).toarray()
        text_features = pd.DataFrame(
            text_matrix,
            columns=[f"text_{feature}" for feature in vectorizer.get_feature_names_out()],
        )
    except ValueError:
        text_features = pd.DataFrame(index=metadata.index)

    numeric_columns = [
        "participants",
        "avg_rating",
        "review_count",
        "registration_count",
        "favorite_count",
    ]
    numeric = metadata[numeric_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    numeric_features = pd.DataFrame(
        MinMaxScaler().fit_transform(numeric),
        columns=[f"num_{column}" for column in numeric_columns],
    )

    event_features = pd.concat(
        [text_features.reset_index(drop=True), numeric_features.reset_index(drop=True)], axis=1
    )
    event_features.index = metadata["event_id"].values
    return event_features


def event_metadata_by_id(event_metadata_df):
    metadata = event_metadata_df.copy() if event_metadata_df is not None else pd.DataFrame()
    if metadata.empty:
        return pd.DataFrame()
    metadata["event_id"] = metadata["event_id"].astype(str)
    if "category" in metadata.columns:
        metadata["category"] = metadata["category"].apply(normalize_category)
    return metadata.set_index("event_id", drop=False)


def get_user_interactions(interactions_df, user_id):
    interactions_df = ensure_columns(
        interactions_df, ["user_id", "event_id", "interaction_value", "interaction_type", "rating"]
    )
    if interactions_df.empty:
        return interactions_df
    interactions_df["user_id"] = interactions_df["user_id"].astype(str)
    interactions_df["event_id"] = interactions_df["event_id"].astype(str)
    interactions_df["interaction_value"] = pd.to_numeric(
        interactions_df["interaction_value"], errors="coerce"
    ).fillna(0.0)
    return interactions_df[interactions_df["user_id"] == str(user_id)]


def get_user_seen_events(interactions_df, user_id):
    user_interactions = get_user_interactions(interactions_df, user_id)
    return set(user_interactions["event_id"].astype(str).tolist())


def normalize_score_map(scores: Dict[str, float]):
    if not scores:
        return {}
    values = np.asarray(list(scores.values()), dtype=float)
    maximum = float(np.max(values))
    minimum = float(np.min(values))
    if maximum == minimum:
        return {event_id: 1.0 if maximum > 0 else 0.0 for event_id in scores}
    return {event_id: float((score - minimum) / (maximum - minimum)) for event_id, score in scores.items()}


def popularity_scores(event_metadata_df):
    metadata = event_metadata_by_id(event_metadata_df)
    if metadata.empty:
        return {}
    numeric = metadata[["participants", "avg_rating", "review_count", "registration_count", "favorite_count"]].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0.0)
    normalized = pd.DataFrame(MinMaxScaler().fit_transform(numeric), index=metadata.index)
    score_values = (
        0.35 * normalized[0]
        + 0.35 * normalized[1]
        + 0.10 * normalized[2]
        + 0.10 * normalized[3]
        + 0.10 * normalized[4]
    )
    return {str(event_id): float(score) for event_id, score in score_values.items()}


def merge_runtime_preferences(preferences_df, user_id, preferences: Optional[Iterable]):
    preferences_df = ensure_columns(preferences_df, ["user_id", "category", "weight"])
    if not preferences:
        return preferences_df

    rows: List[dict] = []
    for preference in preferences:
        if isinstance(preference, dict):
            category = preference.get("category") or preference.get("value")
            weight = preference.get("weight", 1.0)
        else:
            category = preference
            weight = 1.0
        if category:
            rows.append(
                {
                    "user_id": str(user_id),
                    "category": normalize_category(category),
                    "weight": float(weight or 1.0),
                }
            )
    if not rows:
        return preferences_df
    return pd.concat([preferences_df, pd.DataFrame(rows)], ignore_index=True)


def format_recommendations(
    scores: Dict[str, float],
    event_metadata_df,
    method,
    similarity_metric,
    k=5,
    explanation_builder=None,
    debug_builder=None,
    reason_tags_builder=None,
):
    metadata = event_metadata_by_id(event_metadata_df)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    recommendations = []
    for event_id, score in ranked:
        if len(recommendations) >= k:
            break
        if score <= 0:
            continue
        row = metadata.loc[event_id] if event_id in metadata.index else None
        explanation = (
            explanation_builder(event_id, row, score)
            if explanation_builder
            else "Recommended because it matches your CauseEase activity."
        )
        item = {
            "eventId": str(event_id),
            "score": round(float(score), 4),
            "method": method,
            "similarityMetric": similarity_metric,
            "explanation": explanation,
        }
        if reason_tags_builder:
            item["reasonTags"] = reason_tags_builder(event_id, row, score)
        if debug_builder:
            item["debug"] = debug_builder(event_id, row, score)
        recommendations.append(item)
    return recommendations
