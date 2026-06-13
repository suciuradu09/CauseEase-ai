from collaborative_item import recommend_item_based
from collaborative_user import recommend_user_based
from content_based import recommend_content_based
from data_preprocessing import build_event_features, build_interaction_matrix
from hybrid import recommend_hybrid
from profile_recommendations import recommend_from_profile_context
from similar_events import recommend_similar_events
import pandas as pd


def _features_and_matrix(data):
    return build_event_features(data["event_metadata"]), build_interaction_matrix(data["interactions"])


def test_content_based_prefers_matching_preferences_and_excludes_seen(recommendation_dataset):
    features, _ = _features_and_matrix(recommendation_dataset)
    recommendations = recommend_content_based(
        "u-health",
        features,
        recommendation_dataset["interactions"],
        recommendation_dataset["event_metadata"],
        recommendation_dataset["preferences"],
        "cosine",
        3,
    )
    ids = [item["eventId"] for item in recommendations]
    assert "e-health-1" not in ids
    assert "e-health-2" in ids
    assert recommendations[0]["score"] >= recommendations[-1]["score"]
    assert recommendations[0]["explanation"]
    assert "Content similarity" in recommendations[0]["reasonTags"]


def test_content_based_cold_start_uses_preferences(recommendation_dataset):
    features, _ = _features_and_matrix(recommendation_dataset)
    recommendations = recommend_content_based(
        "u-cold",
        features,
        recommendation_dataset["interactions"],
        recommendation_dataset["event_metadata"],
        recommendation_dataset["preferences"],
        "cosine",
        2,
    )
    assert recommendations
    assert recommendations[0]["eventId"] in {"e-health-1", "e-health-2"}


def test_user_based_collaborative_uses_similar_users_and_excludes_seen(recommendation_dataset):
    _, matrix = _features_and_matrix(recommendation_dataset)
    recommendations = recommend_user_based(
        "u-health",
        matrix,
        recommendation_dataset["interactions"],
        recommendation_dataset["event_metadata"],
        "cosine",
        3,
    )
    ids = [item["eventId"] for item in recommendations]
    assert "e-health-2" in ids
    assert "e-health-1" not in ids
    assert all(item["method"] == "user_collaborative" for item in recommendations)
    assert "Similar users" in recommendations[0]["reasonTags"]


def test_user_based_sparse_user_returns_empty_safely(recommendation_dataset):
    _, matrix = _features_and_matrix(recommendation_dataset)
    assert recommend_user_based(
        "missing-user",
        matrix,
        recommendation_dataset["interactions"],
        recommendation_dataset["event_metadata"],
    ) == []


def test_item_based_recommends_similar_unseen_events_sorted(recommendation_dataset):
    _, matrix = _features_and_matrix(recommendation_dataset)
    recommendations = recommend_item_based(
        "u-health",
        matrix,
        recommendation_dataset["event_metadata"],
        "cosine",
        3,
    )
    ids = [item["eventId"] for item in recommendations]
    assert "e-health-1" not in ids
    assert recommendations == sorted(recommendations, key=lambda item: item["score"], reverse=True)
    assert recommendations[0]["reasonTags"]
    assert "Similar events" in recommendations[0]["reasonTags"]


def test_hybrid_combines_scores_with_explanations(recommendation_dataset):
    features, matrix = _features_and_matrix(recommendation_dataset)
    recommendations = recommend_hybrid(
        "u-health",
        features,
        matrix,
        recommendation_dataset["interactions"],
        recommendation_dataset["event_metadata"],
        recommendation_dataset["preferences"],
        recommendation_dataset["user_profiles"],
        "cosine",
        4,
    )
    assert recommendations
    assert all(0 <= item["score"] <= 1 for item in recommendations)
    assert all(item["method"] == "hybrid" for item in recommendations)
    assert all(item["explanation"] for item in recommendations)
    assert all(item["reasonTags"] for item in recommendations)
    assert "Hybrid score" in recommendations[0]["reasonTags"]
    assert recommendations == sorted(recommendations, key=lambda item: item["score"], reverse=True)


def test_hybrid_uses_recommendation_feedback_signal(recommendation_dataset):
    features, matrix = _features_and_matrix(recommendation_dataset)
    feedback_data = recommendation_dataset["feedback"].copy()
    feedback_data = pd.concat(
        [
            feedback_data,
            pd.DataFrame(
                [
                    {
                        "user_id": "u-cold",
                        "event_id": "e-health-1",
                        "feedback_type": "MORE_LIKE_THIS",
                        "recommendation_method": "hybrid",
                        "similarity_metric": "cosine",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    recommendations = recommend_hybrid(
        "u-cold",
        features,
        matrix,
        recommendation_dataset["interactions"],
        recommendation_dataset["event_metadata"],
        recommendation_dataset["preferences"],
        recommendation_dataset["user_profiles"],
        "cosine",
        4,
        feedback_df=feedback_data,
    )

    ids = [item["eventId"] for item in recommendations]
    assert "e-health-1" not in ids
    assert "e-health-2" in ids
    health_recommendation = next(item for item in recommendations if item["eventId"] == "e-health-2")
    assert "Feedback signal" in health_recommendation["reasonTags"]
    assert health_recommendation["debug"]["feedbackScore"] > 0


def test_similar_events_excludes_current_event_and_explains(recommendation_dataset):
    features, matrix = _features_and_matrix(recommendation_dataset)
    recommendations = recommend_similar_events(
        "e-health-1",
        features,
        matrix,
        recommendation_dataset["event_metadata"],
        "cosine",
        3,
    )
    assert recommendations
    assert "e-health-1" not in [item["eventId"] for item in recommendations]
    assert recommendations[0]["explanation"]
    assert recommendations[0]["reasonTags"]


def test_profile_context_recommendations_use_profile_and_viewer_context(recommendation_dataset):
    features, matrix = _features_and_matrix(recommendation_dataset)
    recommendations = recommend_from_profile_context(
        "u-health",
        "u-profile",
        features,
        matrix,
        recommendation_dataset["interactions"],
        recommendation_dataset["event_metadata"],
        recommendation_dataset["preferences"],
        recommendation_dataset["user_profiles"],
        "cosine",
        3,
    )
    ids = [item["eventId"] for item in recommendations]
    assert "e-health-1" not in ids
    assert recommendations
    assert all(item["explanation"] for item in recommendations)
