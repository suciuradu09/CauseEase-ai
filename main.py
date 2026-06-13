import logging
import math

from flask import Flask, jsonify, request

from collaborative_item import recommend_item_based
from collaborative_user import recommend_user_based
from config import HYBRID_WEIGHTS
from content_based import recommend_content_based
from data_handler import fetch_recommendation_data
from data_preprocessing import (
    build_event_features,
    build_interaction_matrix,
    merge_runtime_preferences,
    normalize_score_map,
    popularity_scores,
    format_recommendations,
)
from evaluation import evaluate_recommendations, generate_sample_payload
from hybrid import recommend_hybrid
from organization_recommendations import (
    recommend_audience_insights,
    recommend_collaborations,
    recommend_event_ideas,
    recommend_event_improvements,
    recommend_event_insights,
    recommend_similar_benchmarks,
)
from profile_recommendations import recommend_from_profile_context
from similar_events import recommend_similar_events
from similarity import sanitize_similarity_metric


logging.basicConfig(level=logging.INFO)

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "causeease-ai"})


def _request_body():
    return request.get_json(silent=True) or {}


def _method(value):
    normalized = str(value or "hybrid").strip().lower()
    aliases = {
        "content": "content_based",
        "user_based": "user_collaborative",
        "collaborative_user": "user_collaborative",
        "item_based": "item_collaborative",
        "collaborative_item": "item_collaborative",
    }
    return aliases.get(normalized, normalized if normalized in {
        "content_based",
        "user_collaborative",
        "item_collaborative",
        "hybrid",
    } else "hybrid")


def _load_context(body, user_id):
    data = fetch_recommendation_data()
    data["preferences"] = merge_runtime_preferences(
        data.get("preferences"), user_id, body.get("preferences") or body.get("userPreferences")
    )
    event_features = build_event_features(data["event_metadata"])
    user_event_matrix = build_interaction_matrix(data["interactions"])
    return data, event_features, user_event_matrix


def _fallback_recommendations(data, method, similarity, k):
    scores = normalize_score_map(popularity_scores(data["event_metadata"]))

    def explanation(event_id, row, score):
        return "Recommended because it is popular and highly rated in the CauseEase community."

    def reason_tags(event_id, row, score):
        return ["Cold-start fallback", "Popularity signal"]

    return format_recommendations(scores, data["event_metadata"], method, similarity, k, explanation, None, reason_tags)


def _recommend(data, event_features, user_event_matrix, user_id, method, similarity, k, include_debug=False):
    if method == "content_based":
        recommendations = recommend_content_based(
            user_id,
            event_features,
            data["interactions"],
            data["event_metadata"],
            data["preferences"],
            similarity,
            k,
        )
    elif method == "user_collaborative":
        recommendations = recommend_user_based(
            user_id, user_event_matrix, data["interactions"], data["event_metadata"], similarity, k
        )
    elif method == "item_collaborative":
        recommendations = recommend_item_based(
            user_id, user_event_matrix, data["event_metadata"], similarity, k
        )
    else:
        recommendations = recommend_hybrid(
            user_id,
            event_features,
            user_event_matrix,
            data["interactions"],
            data["event_metadata"],
            data["preferences"],
            data["user_profiles"],
            similarity,
            k,
            HYBRID_WEIGHTS,
            feedback_df=data.get("feedback"),
        )

    if not recommendations:
        recommendations = _fallback_recommendations(data, method, similarity, k)

    if not include_debug:
        for recommendation in recommendations:
            recommendation.pop("debug", None)
    return recommendations[:k]


def _float_or_none(value):
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def _distance_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    start_lat = math.radians(lat1)
    end_lat = math.radians(lat2)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(start_lat) * math.cos(end_lat) * math.sin(d_lon / 2) ** 2
    )
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _map_location_scores(event_metadata_df, latitude, longitude, radius_km):
    latitude = _float_or_none(latitude)
    longitude = _float_or_none(longitude)
    if latitude is None or longitude is None:
        return {}

    radius_km = max(_float_or_none(radius_km) or 25.0, 1.0)
    scores = {}
    for _, row in event_metadata_df.iterrows():
        event_id = str(row.get("event_id"))
        event_latitude = _float_or_none(row.get("latitude"))
        event_longitude = _float_or_none(row.get("longitude"))
        if event_latitude is None or event_longitude is None:
            scores[event_id] = 0.0
            continue
        distance = _distance_km(latitude, longitude, event_latitude, event_longitude)
        scores[event_id] = max(0.0, 1.0 - distance / radius_km)
    return scores


def _map_recommendations(data, base_recommendations, latitude, longitude, radius_km, category, k):
    popularity = normalize_score_map(popularity_scores(data["event_metadata"]))
    location_scores = _map_location_scores(data["event_metadata"], latitude, longitude, radius_km)
    recommendation_scores = {item["eventId"]: float(item.get("score") or 0.0) for item in base_recommendations}
    category_filter = str(category or "").strip().upper()
    metadata = data["event_metadata"].copy()
    metadata["event_id"] = metadata["event_id"].astype(str)
    if category_filter and category_filter != "ALL":
        metadata = metadata[metadata["category"].astype(str).str.upper() == category_filter]

    candidate_ids = set(metadata["event_id"].astype(str).tolist())
    ranked_candidates = {}
    for event_id in candidate_ids:
        ranked_candidates[event_id] = (
            0.70 * recommendation_scores.get(event_id, 0.0)
            + 0.20 * location_scores.get(event_id, 0.0)
            + 0.10 * popularity.get(event_id, 0.0)
        )
    ranked_candidates = normalize_score_map(ranked_candidates)

    def explanation(event_id, row, score):
        base = next((item for item in base_recommendations if item["eventId"] == event_id), None)
        near = location_scores.get(event_id, 0.0) >= 0.55
        if base and near:
            return f"{base.get('explanation')} It is also near your map area."
        if base:
            return base.get("explanation")
        if near:
            return "Recommended because it is close to your location and popular with the community."
        return "Recommended because it is popular with the CauseEase community."

    recommendations = format_recommendations(
        ranked_candidates,
        data["event_metadata"],
        "hybrid",
        "cosine",
        k,
        explanation,
        lambda event_id, row, score: {
            "hybridScore": round(recommendation_scores.get(event_id, 0.0), 4),
            "locationScore": round(location_scores.get(event_id, 0.0), 4),
            "popularityScore": round(popularity.get(event_id, 0.0), 4),
        },
    )
    for item in recommendations:
        tags = ["Hybrid score"]
        if location_scores.get(item["eventId"], 0.0) >= 0.55:
            tags.append("Location context")
            tags.append("Near your location")
        if popularity.get(item["eventId"], 0.0) > 0.05:
            tags.append("Popularity signal")
        item["reasonTags"] = tags
    return recommendations


@app.route("/recommendations", methods=["POST"])
def recommendations():
    body = _request_body()
    user_id = body.get("user_id") or body.get("userId")
    if not user_id:
        return jsonify({"error": "user_id is required"}), 400

    k = int(body.get("num_recommendations") or body.get("limit") or 5)
    method = _method(body.get("method"))
    similarity = sanitize_similarity_metric(body.get("similarity") or body.get("similarityMetric"))
    data, event_features, user_event_matrix = _load_context(body, user_id)
    recommendations = _recommend(
        data,
        event_features,
        user_event_matrix,
        str(user_id),
        method,
        similarity,
        k,
        bool(body.get("debug")),
    )
    return jsonify(recommendations)


@app.route("/recommendations/map", methods=["POST"])
def map_recommendations():
    body = _request_body()
    user_id = body.get("user_id") or body.get("userId")
    if not user_id:
        return jsonify({"error": "user_id is required"}), 400

    k = int(body.get("num_recommendations") or body.get("limit") or 8)
    similarity = sanitize_similarity_metric(body.get("similarity") or body.get("similarityMetric"))
    data, event_features, user_event_matrix = _load_context(body, user_id)
    base_recommendations = _recommend(
        data,
        event_features,
        user_event_matrix,
        str(user_id),
        "hybrid",
        similarity,
        max(k * 3, k),
        True,
    )
    recommendations = _map_recommendations(
        data,
        base_recommendations,
        body.get("latitude"),
        body.get("longitude"),
        body.get("radiusKm") or body.get("radius_km"),
        body.get("category"),
        k,
    )
    for recommendation in recommendations:
        recommendation["similarityMetric"] = similarity
    return jsonify(recommendations)


@app.route("/recommend", methods=["POST"])
def legacy_recommend():
    body = _request_body()
    user_id = body.get("user_id") or body.get("userId")
    if not user_id:
        return jsonify({"error": "user_id is required"}), 400
    k = int(body.get("num_recommendations") or body.get("limit") or 5)
    similarity = sanitize_similarity_metric(body.get("similarity") or "cosine")
    method = _method(body.get("method") or "hybrid")
    data, event_features, user_event_matrix = _load_context(body, user_id)
    recommendations = _recommend(data, event_features, user_event_matrix, str(user_id), method, similarity, k)
    return jsonify([recommendation["eventId"] for recommendation in recommendations])


@app.route("/recommendations/evaluate", methods=["POST"])
def evaluate():
    body = _request_body()
    k = int(body.get("k") or body.get("limit") or 5)
    max_users = int(body.get("maxUsers") or body.get("max_users") or 20)
    methods = body.get("methods")
    similarities = body.get("similarities")
    data = fetch_recommendation_data()
    return jsonify(evaluate_recommendations(data, methods, similarities, k, max_users))


@app.route("/recommendations/similar", methods=["POST"])
def similar_recommendations():
    body = _request_body()
    event_id = body.get("event_id") or body.get("eventId")
    if not event_id:
        return jsonify({"error": "event_id is required"}), 400
    k = int(body.get("num_recommendations") or body.get("limit") or 5)
    similarity = sanitize_similarity_metric(body.get("similarity") or body.get("similarityMetric"))
    data = fetch_recommendation_data()
    event_features = build_event_features(data["event_metadata"])
    user_event_matrix = build_interaction_matrix(data["interactions"])
    return jsonify(
        recommend_similar_events(
            str(event_id),
            event_features,
            user_event_matrix,
            data["event_metadata"],
            similarity,
            k,
        )
    )


@app.route("/recommendations/profile", methods=["POST"])
def profile_recommendations():
    body = _request_body()
    user_id = body.get("user_id") or body.get("userId")
    profile_user_id = body.get("profile_user_id") or body.get("profileUserId")
    if not user_id or not profile_user_id:
        return jsonify({"error": "user_id and profile_user_id are required"}), 400

    k = int(body.get("num_recommendations") or body.get("limit") or 5)
    similarity = sanitize_similarity_metric(body.get("similarity") or body.get("similarityMetric"))
    data, event_features, user_event_matrix = _load_context(body, user_id)
    data["preferences"] = merge_runtime_preferences(
        data.get("preferences"),
        profile_user_id,
        body.get("profilePreferences"),
    )
    return jsonify(
        recommend_from_profile_context(
            str(user_id),
            str(profile_user_id),
            event_features,
            user_event_matrix,
            data["interactions"],
            data["event_metadata"],
            data["preferences"],
            data["user_profiles"],
            similarity,
            k,
            HYBRID_WEIGHTS,
            feedback_df=data.get("feedback"),
        )
    )


@app.route("/recommendations/feedback", methods=["POST"])
def feedback():
    body = _request_body()
    return jsonify({"status": "received", "feedback": body})


@app.route("/recommendations/generate-test-data", methods=["POST"])
def generate_test_data():
    body = _request_body()
    user_count = int(body.get("userCount") or body.get("user_count") or 10)
    event_count = int(body.get("eventCount") or body.get("event_count") or 16)
    return jsonify(generate_sample_payload(user_count, event_count))


def _organization_id(body):
    return body.get("organization_id") or body.get("organizationId")


@app.route("/organization-recommendations/event-ideas", methods=["POST"])
def organization_event_ideas():
    body = _request_body()
    organization_id = _organization_id(body)
    if not organization_id:
        return jsonify({"error": "organization_id is required"}), 400
    data = fetch_recommendation_data()
    return jsonify(recommend_event_ideas(data, str(organization_id), body.get("limit") or 4))


@app.route("/organization-recommendations/audience-insights", methods=["POST"])
def organization_audience_insights():
    body = _request_body()
    organization_id = _organization_id(body)
    if not organization_id:
        return jsonify({"error": "organization_id is required"}), 400
    data = fetch_recommendation_data()
    return jsonify(
        recommend_audience_insights(
            data,
            str(organization_id),
            body.get("event_id") or body.get("eventId"),
            body.get("limit") or 4,
        )
    )


@app.route("/organization-recommendations/collaborations", methods=["POST"])
def organization_collaborations():
    body = _request_body()
    organization_id = _organization_id(body)
    if not organization_id:
        return jsonify({"error": "organization_id is required"}), 400
    data = fetch_recommendation_data()
    return jsonify(
        recommend_collaborations(
            data,
            str(organization_id),
            body.get("event_id") or body.get("eventId"),
            body.get("limit") or 4,
        )
    )


@app.route("/organization-recommendations/event-insights", methods=["POST"])
def organization_event_insights():
    body = _request_body()
    organization_id = _organization_id(body)
    event_id = body.get("event_id") or body.get("eventId")
    if not organization_id or not event_id:
        return jsonify({"error": "organization_id and event_id are required"}), 400
    data = fetch_recommendation_data()
    return jsonify(recommend_event_insights(data, str(organization_id), str(event_id)))


@app.route("/organization-recommendations/event-improvements", methods=["POST"])
def organization_event_improvements():
    body = _request_body()
    organization_id = _organization_id(body)
    event_id = body.get("event_id") or body.get("eventId")
    if not organization_id or not event_id:
        return jsonify({"error": "organization_id and event_id are required"}), 400
    data = fetch_recommendation_data()
    return jsonify(recommend_event_improvements(data, str(organization_id), str(event_id)))


@app.route("/organization-recommendations/event-benchmarks", methods=["POST"])
def organization_event_benchmarks():
    body = _request_body()
    organization_id = _organization_id(body)
    event_id = body.get("event_id") or body.get("eventId")
    if not organization_id or not event_id:
        return jsonify({"error": "organization_id and event_id are required"}), 400
    data = fetch_recommendation_data()
    return jsonify(recommend_similar_benchmarks(data, str(organization_id), str(event_id), body.get("limit") or 4))


if __name__ == "__main__":
    app.run(port=5000)
