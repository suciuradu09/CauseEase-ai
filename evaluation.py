import random
from copy import deepcopy

import pandas as pd

from collaborative_item import recommend_item_based
from collaborative_user import recommend_user_based
from content_based import recommend_content_based
from data_preprocessing import (
    build_event_features,
    build_interaction_matrix,
    event_metadata_by_id,
    normalize_category,
)
from hybrid import recommend_hybrid


def generate_sample_dataset(user_count=10, event_count=16):
    categories = [
        "EDUCATIONAL_SEMINAR",
        "HEALTH_AWARENESS",
        "ENVIRONMENTAL_CLEANUP",
        "ANIMAL_CARE",
        "VOLUNTEERING",
        "FUNDRAISING_DINNER",
        "COMMUNITY_MEETING",
    ]
    events = []
    for index in range(event_count):
        category = categories[index % len(categories)]
        events.append(
            {
                "event_id": f"sample-event-{index + 1}",
                "name": f"{category.replace('_', ' ').title()} Event {index + 1}",
                "description": f"A community event focused on {category.replace('_', ' ').lower()}.",
                "address": "Bucharest, Romania" if index % 2 == 0 else "Cluj-Napoca, Romania",
                "category": category,
                "latitude": "",
                "longitude": "",
                "participants": 10 + index * 3,
                "organization": f"Organization {index % 4 + 1}",
                "avg_rating": 3.5 + (index % 4) * 0.3,
                "review_count": index % 6,
                "registration_count": 4 + index % 8,
                "favorite_count": 2 + index % 5,
            }
        )

    interactions = []
    preferences = []
    random.seed(42)
    for user_index in range(user_count):
        user_id = f"sample-user-{user_index + 1}"
        liked_category = categories[user_index % len(categories)]
        preferences.append({"user_id": user_id, "category": liked_category, "weight": 1.0})
        for event in events:
            same_category = event["category"] == liked_category
            if same_category or random.random() < 0.18:
                interactions.append(
                    {
                        "user_id": user_id,
                        "event_id": event["event_id"],
                        "interaction_value": 4.0 if same_category else 2.0,
                        "interaction_type": "SAMPLE",
                        "rating": 5.0 if same_category else 4.0,
                    }
                )

    users = [
        {"user_id": f"sample-user-{index + 1}", "city": "Bucharest", "county": "", "country": "Romania"}
        for index in range(user_count)
    ]
    return {
        "interactions": pd.DataFrame(interactions),
        "event_metadata": pd.DataFrame(events),
        "preferences": pd.DataFrame(preferences),
        "user_profiles": pd.DataFrame(users),
        "reviews": pd.DataFrame(),
        "registrations": pd.DataFrame(),
        "favorites": pd.DataFrame(),
        "feedback": pd.DataFrame(),
    }


def generate_sample_payload(user_count=10, event_count=16):
    data = generate_sample_dataset(user_count, event_count)
    return {
        "users": data["user_profiles"].to_dict(orient="records"),
        "events": data["event_metadata"].to_dict(orient="records"),
        "interactions": data["interactions"].to_dict(orient="records"),
        "preferences": data["preferences"].to_dict(orient="records"),
    }


def _run_method(data, user_id, method, similarity, k):
    interactions = data["interactions"]
    event_metadata = data["event_metadata"]
    preferences = data.get("preferences", pd.DataFrame())
    user_profiles = data.get("user_profiles", pd.DataFrame())
    event_features = build_event_features(event_metadata)
    user_event_matrix = build_interaction_matrix(interactions)

    if method == "content_based":
        return recommend_content_based(
            user_id, event_features, interactions, event_metadata, preferences, similarity, k
        )
    if method == "user_collaborative":
        return recommend_user_based(user_id, user_event_matrix, interactions, event_metadata, similarity, k)
    if method == "item_collaborative":
        return recommend_item_based(user_id, user_event_matrix, event_metadata, similarity, k)
    return recommend_hybrid(
        user_id,
        event_features,
        user_event_matrix,
        interactions,
        event_metadata,
        preferences,
        user_profiles,
        similarity,
        k,
        feedback_df=data.get("feedback", pd.DataFrame()),
    )


def _diversity(recommendation_ids, event_metadata_df):
    if not recommendation_ids:
        return 0.0
    metadata = event_metadata_by_id(event_metadata_df)
    categories = {
        normalize_category(metadata.loc[event_id]["category"])
        for event_id in recommendation_ids
        if event_id in metadata.index
    }
    return len(categories) / len(recommendation_ids)


def _category_relevance_credit(recommendation_ids, holdout_events, event_metadata_df):
    if not recommendation_ids or not holdout_events:
        return 0.0
    metadata = event_metadata_by_id(event_metadata_df)
    if metadata.empty:
        return 0.0

    holdout_categories = {
        normalize_category(metadata.loc[event_id]["category"])
        for event_id in holdout_events
        if event_id in metadata.index
    }

    credit = 0.0
    for recommendation_id in recommendation_ids:
        if recommendation_id in holdout_events:
            credit += 1.0
            continue
        if recommendation_id in metadata.index:
            recommendation_category = normalize_category(metadata.loc[recommendation_id]["category"])
            if recommendation_category in holdout_categories:
                credit += 0.5

    return min(float(len(holdout_events)), credit)


def evaluate_recommendations(data, methods=None, similarities=None, k=5, max_users=20):
    methods = methods or ["content_based", "user_collaborative", "item_collaborative", "hybrid"]
    similarities = similarities or ["cosine", "pearson", "jaccard"]
    interactions = data.get("interactions", pd.DataFrame()).copy()
    generated_data_used = False

    if interactions.empty or interactions.groupby("user_id").size().max() < 2:
        data = generate_sample_dataset()
        interactions = data["interactions"].copy()
        generated_data_used = True

    interactions["interaction_value"] = pd.to_numeric(
        interactions["interaction_value"], errors="coerce"
    ).fillna(0.0)
    positive = interactions[interactions["interaction_value"] > 0]
    event_count = max(len(data["event_metadata"]), 1)
    results = []

    for method in methods:
        for similarity in similarities:
            evaluated_users = 0
            hits = 0
            total_recommended = 0
            total_relevant = 0
            absolute_errors = []
            squared_errors = []
            recommended_catalog = set()
            diversity_values = []

            for user_id, group in positive.groupby("user_id"):
                if evaluated_users >= max_users:
                    break
                unique_user_events = (
                    group["event_id"]
                    .dropna()
                    .astype(str)
                    .drop_duplicates()
                    .tolist()
                )
                if len(unique_user_events) < 2:
                    continue

                holdout_size = min(
                    max(1, round(len(unique_user_events) * 0.3)),
                    max(1, min(k, len(unique_user_events) - 1)),
                )
                holdout_events = set(unique_user_events[-holdout_size:])
                train_interactions = interactions[
                    ~(
                        (interactions["user_id"].astype(str) == str(user_id))
                        & (interactions["event_id"].astype(str).isin(holdout_events))
                    )
                ]
                local_data = deepcopy(data)
                local_data["interactions"] = train_interactions
                recommendations = _run_method(local_data, user_id, method, similarity, k)
                recommendation_ids = [str(item["eventId"]) for item in recommendations]
                recommendation_scores = {str(item["eventId"]): item["score"] for item in recommendations}

                hits += _category_relevance_credit(recommendation_ids, holdout_events, data["event_metadata"])
                total_recommended += max(len(recommendation_ids), 1)
                total_relevant += len(holdout_events)
                for holdout_event in holdout_events:
                    predicted_score = min(float(recommendation_scores.get(holdout_event, 0.0)), 1.0)
                    absolute_errors.append(abs(1.0 - predicted_score))
                    squared_errors.append((1.0 - predicted_score) ** 2)
                recommended_catalog.update(recommendation_ids)
                diversity_values.append(_diversity(recommendation_ids, data["event_metadata"]))
                evaluated_users += 1

            precision = hits / total_recommended if total_recommended else 0.0
            recall = hits / total_relevant if total_relevant else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
            mae = sum(absolute_errors) / len(absolute_errors) if absolute_errors else 0.0
            rmse = (sum(squared_errors) / len(squared_errors)) ** 0.5 if squared_errors else 0.0
            diversity = sum(diversity_values) / len(diversity_values) if diversity_values else 0.0
            coverage = len(recommended_catalog) / event_count

            results.append(
                {
                    "method": method,
                    "similarityMetric": similarity,
                    "evaluatedUsers": evaluated_users,
                    "precisionAtK": round(precision, 4),
                    "recallAtK": round(recall, 4),
                    "f1Score": round(f1, 4),
                    "mae": round(mae, 4),
                    "rmse": round(rmse, 4),
                    "diversity": round(diversity, 4),
                    "coverage": round(coverage, 4),
                }
            )

    return {
        "k": k,
        "generatedDataUsed": generated_data_used,
        "results": results,
    }
