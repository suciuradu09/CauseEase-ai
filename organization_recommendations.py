from __future__ import annotations

from collections import Counter, defaultdict

import pandas as pd

from content_based import recommend_content_based
from data_preprocessing import build_event_features, build_interaction_matrix, normalize_category, normalize_score_map
from hybrid import recommend_hybrid
from similar_events import recommend_similar_events
from similarity import similarities_to_matrix


def _safe_limit(limit, default=4):
    try:
        return max(1, min(int(limit or default), 8))
    except (TypeError, ValueError):
        return default


def _text(value, fallback=""):
    if value is None:
        return fallback
    if pd.isna(value):
        return fallback
    value = str(value).strip()
    return value if value else fallback


def _readable(category):
    return normalize_category(_text(category, "OTHER")).replace("_", " ").title()


def _norm(value):
    return _text(value).lower()


def _same_city(first, second):
    first = _norm(first)
    second = _norm(second)
    return bool(first and second and (first in second or second in first))


def _number(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _score_from(value, maximum):
    return min(1.0, max(0.0, _number(value) / max(1.0, _number(maximum, 1.0))))


def _organization(data, organization_id):
    organizations = data.get("organizations", pd.DataFrame())
    if organizations.empty or "organization_id" not in organizations.columns:
        return {}
    match = organizations[organizations["organization_id"].astype(str) == str(organization_id)]
    return match.iloc[0].to_dict() if not match.empty else {}


def _events(data):
    events = data.get("event_metadata", pd.DataFrame()).copy()
    if "event_id" not in events.columns:
        events["event_id"] = []
    for column in [
        "organization_id",
        "name",
        "description",
        "address",
        "category",
        "status",
        "participants",
        "organization",
        "organization_city",
        "avg_rating",
        "review_count",
        "registration_count",
        "favorite_count",
    ]:
        if column not in events.columns:
            events[column] = ""
    events["event_id"] = events["event_id"].astype(str)
    events["organization_id"] = events["organization_id"].astype(str)
    events["category"] = events["category"].apply(normalize_category)
    return events


def _organization_events(data, organization_id):
    events = _events(data)
    if organization_id and "organization_id" in events.columns:
        owned = events[events["organization_id"].astype(str) == str(organization_id)]
        if not owned.empty:
            return owned
    organization = _organization(data, organization_id)
    name = _text(organization.get("name"))
    if name:
        return events[events["organization"].astype(str).str.lower() == name.lower()]
    return events.iloc[0:0]


def _parse_domains(value):
    raw = _text(value)
    if not raw:
        return []
    cleaned = raw.replace("[", ",").replace("]", ",").replace("{", ",").replace("}", ",")
    cleaned = cleaned.replace(";", ",")
    return [normalize_category(item) for item in cleaned.split(",") if _text(item)]


def _context_categories(data, organization_id, event_id=None):
    if event_id:
        events = _events(data)
        match = events[events["event_id"].astype(str) == str(event_id)]
        if not match.empty:
            return [_text(match.iloc[0].get("category"), "VOLUNTEERING").upper()]

    organization = _organization(data, organization_id)
    categories = _parse_domains(organization.get("domains"))
    owned = _organization_events(data, organization_id)
    categories.extend(
        _text(category).upper()
        for category in owned.get("category", pd.Series(dtype=str)).tolist()
        if _text(category)
    )
    ordered = []
    for category in categories:
        if category and category not in ordered:
            ordered.append(category)
    return ordered or ["VOLUNTEERING", "COMMUNITY_MEETING"]


def _category_stats(data):
    events = _events(data)
    stats = defaultdict(lambda: {
        "event_count": 0,
        "participants": 0.0,
        "registrations": 0.0,
        "favorites": 0.0,
        "positive_reviews": 0.0,
        "preference_mentions": 0.0,
    })
    for _, event in events.iterrows():
        category = _text(event.get("category"), "OTHER").upper()
        stats[category]["event_count"] += 1
        stats[category]["participants"] += _number(event.get("participants"))
        stats[category]["registrations"] += _number(event.get("registration_count"))
        stats[category]["favorites"] += _number(event.get("favorite_count"))
        if _number(event.get("avg_rating")) >= 4:
            stats[category]["positive_reviews"] += _number(event.get("review_count"))

    preferences = data.get("preferences", pd.DataFrame())
    if not preferences.empty and "category" in preferences.columns:
        for category in preferences["category"].dropna().astype(str):
            stats[category.upper()]["preference_mentions"] += 1
    return stats


def _category_demand(stat):
    return (
        stat["registrations"] * 2.0
        + stat["favorites"] * 1.5
        + stat["positive_reviews"] * 2.0
        + stat["preference_mentions"]
        + stat["participants"]
    )


def _city_for_org_or_events(data, organization_id):
    organization = _organization(data, organization_id)
    if _text(organization.get("city")):
        return _text(organization.get("city"))
    owned = _organization_events(data, organization_id)
    cities = [
        _text(value)
        for value in owned.get("organization_city", pd.Series(dtype=str)).tolist()
        if _text(value)
    ]
    if cities:
        return Counter(cities).most_common(1)[0][0]
    all_cities = [
        _text(value)
        for value in _events(data).get("organization_city", pd.Series(dtype=str)).tolist()
        if _text(value)
    ]
    return Counter(all_cities).most_common(1)[0][0] if all_cities else "Romania"


def _title_suggestion(category, weekend_pattern=False):
    prefix = "Weekend " if weekend_pattern else "Create a "
    readable = _readable(category)
    if category in {"EDUCATIONAL_SEMINAR", "BOOK_FAIR", "WORKSHOP"}:
        return prefix + "Education Workshop"
    if category == "HEALTH_AWARENESS":
        return prefix + "Health Awareness Event"
    if category == "ENVIRONMENTAL_CLEANUP":
        return prefix + "Community Cleanup"
    if category == "ANIMAL_CARE":
        return prefix + "Animal Care Volunteering Day"
    if category == "SOCIAL_GATHERING":
        return prefix + "Social Support Campaign"
    if category == "FUNDRAISING_DINNER":
        return prefix + "Fundraising Event"
    if category in {"CHARITY_RUN", "SPORTS_EVENT"}:
        return prefix + "Charity Sports Event"
    return prefix + readable + " Event"


def _organization_profile_context(data, organization_id):
    events = _events(data)
    owned = _organization_events(data, organization_id)
    synthetic_user_id = f"organization:{organization_id}"

    interactions = data.get("interactions", pd.DataFrame()).copy()
    if interactions.empty:
        interactions = pd.DataFrame(columns=["user_id", "event_id", "interaction_value", "interaction_type", "rating"])
    owned_rows = []
    for _, event in owned.iterrows():
        owned_rows.append({
            "user_id": synthetic_user_id,
            "event_id": str(event.get("event_id")),
            "interaction_value": max(
                1.0,
                _number(event.get("registration_count"))
                + _number(event.get("favorite_count")) * 0.6
                + _number(event.get("avg_rating")),
            ),
            "interaction_type": "ORGANIZATION_HISTORY",
            "rating": _number(event.get("avg_rating")),
        })
    if owned_rows:
        interactions = pd.concat([interactions, pd.DataFrame(owned_rows)], ignore_index=True)

    preferences = data.get("preferences", pd.DataFrame()).copy()
    if preferences.empty:
        preferences = pd.DataFrame(columns=["user_id", "category", "weight"])
    preference_rows = [
        {"user_id": synthetic_user_id, "category": category, "weight": 1.0}
        for category in _context_categories(data, organization_id)
    ]
    if preference_rows:
        preferences = pd.concat([preferences, pd.DataFrame(preference_rows)], ignore_index=True)

    user_profiles = data.get("user_profiles", pd.DataFrame()).copy()
    if user_profiles.empty:
        user_profiles = pd.DataFrame(columns=["user_id", "city", "county", "country"])
    organization = _organization(data, organization_id)
    user_profiles = pd.concat([
        user_profiles,
        pd.DataFrame([{
            "user_id": synthetic_user_id,
            "city": _text(organization.get("city"), _city_for_org_or_events(data, organization_id)),
            "county": _text(organization.get("county")),
            "country": _text(organization.get("country"), "Romania"),
        }]),
    ], ignore_index=True)

    profile_data = {
        **data,
        "event_metadata": events,
        "interactions": interactions,
        "preferences": preferences,
        "user_profiles": user_profiles,
    }
    return synthetic_user_id, build_event_features(events), build_interaction_matrix(interactions), profile_data


def _organization_relevance_recommendations(data, organization_id, limit=12):
    user_id, event_features, user_event_matrix, profile_data = _organization_profile_context(data, organization_id)
    recommendations = recommend_hybrid(
        user_id,
        event_features,
        user_event_matrix,
        profile_data["interactions"],
        profile_data["event_metadata"],
        profile_data["preferences"],
        profile_data["user_profiles"],
        "cosine",
        max(limit, 8),
    )
    if not recommendations:
        recommendations = recommend_content_based(
            user_id,
            event_features,
            profile_data["interactions"],
            profile_data["event_metadata"],
            profile_data["preferences"],
            "cosine",
            max(limit, 8),
        )
    for item in recommendations:
        item.setdefault("reasonTags", [])
        if item.get("method") == "hybrid":
            item["reasonTags"].append("Hybrid score")
        elif item.get("method") == "content_based":
            item["reasonTags"].append("Content similarity")
    return recommendations[:limit], event_features, user_event_matrix, profile_data


def _category_relevance_scores(data, organization_id):
    recommendations, _, _, _ = _organization_relevance_recommendations(data, organization_id, 20)
    events = _events(data).set_index("event_id", drop=False)
    scores = defaultdict(float)
    tags = defaultdict(set)
    for recommendation in recommendations:
        event_id = str(recommendation.get("eventId"))
        if event_id not in events.index:
            continue
        category = _text(events.loc[event_id].get("category"), "OTHER").upper()
        scores[category] += _number(recommendation.get("score"))
        tags[category].update(recommendation.get("reasonTags") or [])
    normalized = normalize_score_map(scores)
    return normalized, tags, recommendations


def _platform_category_audience_scores(data):
    events = _events(data).set_index("event_id", drop=False)
    interactions = data.get("interactions", pd.DataFrame())
    scores = defaultdict(float)
    if not interactions.empty:
        for _, row in interactions.iterrows():
            event_id_value = str(row.get("event_id"))
            if event_id_value not in events.index:
                continue
            category = _text(events.loc[event_id_value].get("category")).upper()
            scores[category] += max(0.5, _number(row.get("interaction_value"), 1.0))
    preferences = data.get("preferences", pd.DataFrame())
    if not preferences.empty and "category" in preferences.columns:
        for category in preferences["category"].dropna().astype(str):
            scores[category.upper()] += 1.0
    return scores


def _event_similarity_recommendations(data, event_id, limit=6):
    events = _events(data)
    event_features = build_event_features(events)
    user_event_matrix = build_interaction_matrix(data.get("interactions", pd.DataFrame()))
    return recommend_similar_events(event_id, event_features, user_event_matrix, events, "cosine", limit)


def _organization_similarity_scores(data, organization_id, event_id=None):
    organizations = data.get("organizations", pd.DataFrame())
    if organizations.empty:
        return {}
    events = _events(data)
    event_features = build_event_features(events)
    current_events = _organization_events(data, organization_id)
    if event_id:
        current_events = events[events["event_id"].astype(str) == str(event_id)]
    current_ids = [event_id for event_id in current_events["event_id"].astype(str).tolist() if event_id in event_features.index]
    if not current_ids or event_features.empty:
        return {}
    current_vector = event_features.loc[current_ids].mean(axis=0).values
    scores = {}
    for _, organization in organizations.iterrows():
        other_id = str(organization.get("organization_id"))
        if other_id == str(organization_id):
            continue
        other_events = events[events["organization_id"].astype(str) == other_id]
        other_ids = [event_id for event_id in other_events["event_id"].astype(str).tolist() if event_id in event_features.index]
        if not other_ids:
            continue
        other_vector = event_features.loc[other_ids].mean(axis=0).values.reshape(1, -1)
        scores[other_id] = max(0.0, float(similarities_to_matrix(current_vector, other_vector, "cosine")[0]))
    return normalize_score_map(scores)


def recommend_event_ideas(data, organization_id, limit=4):
    limit = _safe_limit(limit)
    city = _city_for_org_or_events(data, organization_id)
    context = _context_categories(data, organization_id)
    stats = _category_stats(data)
    relevance_scores, relevance_tags, _ = _category_relevance_scores(data, organization_id)
    high_relevance = sorted(relevance_scores, key=relevance_scores.get, reverse=True)
    high_demand = sorted(stats, key=lambda category: _category_demand(stats[category]), reverse=True)[:8]
    categories = list(dict.fromkeys(high_relevance + context + high_demand))
    events = _events(data)
    owned = _organization_events(data, organization_id)
    weekend_pattern = False
    if "start_time" in owned.columns and not owned.empty:
        weekend_pattern = False

    recommendations = []
    for category in categories:
        stat = stats[category]
        local_supply = len(
            events[
                (events["category"].astype(str).str.upper() == category)
                & (
                    events["address"].astype(str).str.lower().str.contains(city.lower(), na=False)
                    | events["organization_city"].astype(str).str.lower().str.contains(city.lower(), na=False)
                )
                & (events["status"].astype(str).str.upper() != "INACTIVE")
            ]
        )
        domain_match = category in context
        relevance_score = relevance_scores.get(category, 0.0)
        demand_score = _score_from(_category_demand(stat), 80)
        supply_gap_score = _score_from(max(0, 4 - local_supply), 4)
        score = min(0.98, 0.65 * relevance_score + 0.20 * demand_score + 0.10 * supply_gap_score + (0.05 if domain_match else 0))
        if score <= 0:
            continue
        tags = list(relevance_tags.get(category, set())) or ["Content similarity"]
        tags.extend([
            "Organization profile" if domain_match else "Audience demand",
            "Popularity signal",
        ])
        if local_supply <= 2:
            tags.append("Low local supply")
        recommendations.append({
            "suggestedTitle": _title_suggestion(category, weekend_pattern),
            "category": _readable(category),
            "city": city,
            "description": f"Plan a focused {_readable(category).lower()} event with clear volunteer roles and measurable community impact.",
            "score": round(score, 4),
            "explanation": f"{_readable(category)} is suggested from hybrid recommendation signals, content similarity to your organization history, and platform demand in {city}.",
            "reasonTags": list(dict.fromkeys(tags)),
            "interestLevel": "High relevance" if score >= 0.75 else "Medium relevance" if score >= 0.55 else "Emerging opportunity",
            "expectedAudienceSize": max(8, round((stat["participants"] + stat["registrations"] + stat["favorites"]) / max(1, stat["event_count"]))),
        })
    return sorted(recommendations, key=lambda item: item["score"], reverse=True)[:limit]


def recommend_audience_insights(data, organization_id, event_id=None, limit=4):
    limit = _safe_limit(limit)
    context = set(_context_categories(data, organization_id, event_id))
    organization_relevance_scores, _, _ = _category_relevance_scores(data, organization_id)
    relevance_scores = defaultdict(float)
    if not event_id:
        relevance_scores.update(organization_relevance_scores)
    else:
        for category in context:
            relevance_scores[category] = max(
                relevance_scores.get(category, 0.0),
                organization_relevance_scores.get(category, 0.0),
            )
    if event_id:
        for recommendation in _event_similarity_recommendations(data, event_id, 8):
            matched = _events(data)
            matched = matched[matched["event_id"].astype(str) == str(recommendation.get("eventId"))]
            if not matched.empty:
                relevance_scores[_text(matched.iloc[0].get("category"), "OTHER").upper()] = max(
                    relevance_scores.get(_text(matched.iloc[0].get("category"), "OTHER").upper(), 0.0),
                    _number(recommendation.get("score")),
                )
    interactions = data.get("interactions", pd.DataFrame())
    events = _events(data).set_index("event_id", drop=False)
    user_profiles = data.get("user_profiles", pd.DataFrame())
    city_by_user = {}
    if not user_profiles.empty and {"user_id", "city"}.issubset(user_profiles.columns):
        city_by_user = dict(zip(user_profiles["user_id"].astype(str), user_profiles["city"].astype(str)))

    category_scores = defaultdict(float)
    city_scores = Counter()
    if not interactions.empty:
        for _, row in interactions.iterrows():
            event_id_value = str(row.get("event_id"))
            if event_id_value not in events.index:
                continue
            category = _text(events.loc[event_id_value].get("category")).upper()
            if category in context or relevance_scores.get(category, 0.0) > 0:
                weight = max(0.5, _number(row.get("interaction_value"), 1.0))
                category_scores[category] += weight * (1.0 + relevance_scores.get(category, 0.0))
                city = city_by_user.get(str(row.get("user_id"))) or _text(events.loc[event_id_value].get("organization_city"))
                if city:
                    city_scores[city] += 1

    preferences = data.get("preferences", pd.DataFrame())
    preference_scores = Counter()
    if not preferences.empty and "category" in preferences.columns:
        for category in preferences["category"].dropna().astype(str):
            if category.upper() in context or category.upper() in category_scores:
                preference_scores[_readable(category)] += 1

    if relevance_scores:
        for category, score in relevance_scores.items():
            category_scores[category] += score * 10
    ranked_categories = [category for category, _ in sorted(category_scores.items(), key=lambda item: item[1], reverse=True)]
    if not ranked_categories:
        ranked_categories = list(context)
    top_cities = [city for city, _ in city_scores.most_common(3)] or [_city_for_org_or_events(data, organization_id)]

    insights = []
    if ranked_categories:
        primary = [_readable(category) for category in ranked_categories[:3]]
        if event_id:
            platform_scores = _platform_category_audience_scores(data)
            normalization_max = max(40.0, max(platform_scores.values() or [40.0]))
            primary_score = max(category_scores.values() or [0.0])
            interest_score = _score_from(primary_score, normalization_max)
        else:
            interest_score = _score_from(sum(category_scores.values()) or len(primary) * 5, 40)
        insights.append({
            "segmentName": " + ".join(primary),
            "categories": primary,
            "cities": top_cities,
            "interestScore": round(interest_score, 4),
            "explanation": "This segment is based on hybrid recommendation output, similar event activity and aggregated user interactions.",
            "reasonTags": ["Hybrid score", "Similar events", "Aggregated user interests"],
            "promotionMessage": "Promote the event around concrete local impact and easy participation.",
        })

    if preference_scores:
        categories = [category for category, _ in preference_scores.most_common(3)]
        insights.append({
            "segmentName": "Interest-based audience",
            "categories": categories,
            "cities": top_cities,
            "interestScore": round(_score_from(sum(preference_scores.values()), 25), 4),
            "explanation": "These interests appear frequently in profiles connected to algorithmically similar event activity.",
            "reasonTags": ["Content similarity", "User preferences", "Cause overlap"],
            "promotionMessage": "Use cause-specific messaging that clearly names the audience impact.",
        })

    if not insights:
        categories = [_readable(category) for category in context]
        insights.append({
            "segmentName": "Local community audience",
            "categories": categories,
            "cities": top_cities,
            "interestScore": 0.55,
            "explanation": "Algorithmic audience data is sparse, so this uses organization profile categories until more interactions are available.",
            "reasonTags": ["Cold-start fallback", "Organization profile"],
            "promotionMessage": "Invite local supporters with a clear call to participate.",
        })
    return insights[:limit]


def recommend_collaborations(data, organization_id, event_id=None, limit=4):
    limit = _safe_limit(limit)
    organizations = data.get("organizations", pd.DataFrame())
    events = _events(data)
    current = _organization(data, organization_id)
    current_categories = set(_context_categories(data, organization_id, event_id))
    current_city = _text(current.get("city"), _city_for_org_or_events(data, organization_id))
    organization_similarity = _organization_similarity_scores(data, organization_id, event_id)
    recommendations = []

    if organizations.empty:
        return recommendations

    for _, other in organizations.iterrows():
        other_id = str(other.get("organization_id"))
        if other_id == str(organization_id):
            continue
        other_events = events[events["organization_id"].astype(str) == other_id]
        other_categories = set(_parse_domains(other.get("domains")))
        other_categories.update(
            _text(category).upper()
            for category in other_events.get("category", pd.Series(dtype=str)).tolist()
            if _text(category)
        )
        overlap = current_categories.intersection(other_categories)
        same_city = _same_city(current_city, other.get("city"))
        complementary = bool(not overlap and current_categories and other_categories)
        participants = sum(_number(value) for value in other_events.get("participants", pd.Series(dtype=float)).tolist())
        content_similarity = organization_similarity.get(other_id, 0.0)
        audience_overlap = _score_from(len(overlap), max(1, len(current_categories)))
        popularity_signal = min(1.0, participants / 120.0)
        location_context = 1.0 if same_city else 0.0
        score = min(
            0.95,
            0.55 * content_similarity
            + 0.20 * audience_overlap
            + 0.15 * popularity_signal
            + 0.10 * location_context
            + (0.05 if complementary else 0),
        )
        if score <= 0:
            continue
        tags = []
        if content_similarity > 0:
            tags.append("Content similarity")
        if overlap:
            tags.append("Audience overlap")
        if same_city:
            tags.append("Location context")
        if complementary:
            tags.append("Complementary causes")
        if participants > 20:
            tags.append("Popularity signal")
        name = _text(other.get("name"), "CauseEase organization")
        if content_similarity > 0.5:
            explanation = f"{name} is recommended because its event content and audience signals are similar to yours."
        elif overlap:
            explanation = f"{name} has overlapping audience interests and related event categories."
        elif complementary:
            explanation = f"{name} has complementary causes that could broaden your campaign reach."
        else:
            explanation = f"{name} is active on CauseEase and has useful auxiliary similarity signals."
        recommendations.append({
            "organizationId": other_id,
            "organizationName": name,
            "email": _text(other.get("email")),
            "city": _text(other.get("city"), "Romania"),
            "categories": [_readable(category) for category in sorted(other_categories)] or ["Community"],
            "description": _text(other.get("description")),
            "score": round(score, 4),
            "explanation": explanation,
            "reasonTags": tags or ["Cold-start fallback"],
        })
    return sorted(recommendations, key=lambda item: item["score"], reverse=True)[:limit]


def recommend_event_insights(data, organization_id, event_id):
    events = _events(data)
    match = events[events["event_id"].astype(str) == str(event_id)]
    if match.empty:
        return []
    event = match.iloc[0]
    category = _readable(event.get("category"))
    city = _text(event.get("organization_city"), _city_for_org_or_events(data, organization_id))
    reviews = int(_number(event.get("review_count")))
    avg_rating = _number(event.get("avg_rating"))
    registrations = int(_number(event.get("registration_count")))
    favorites = int(_number(event.get("favorite_count")))
    similar = _event_similarity_recommendations(data, event_id, 6)
    similar_score = sum(_number(item.get("score")) for item in similar) / max(1, len(similar))
    audience = recommend_audience_insights(data, organization_id, event_id, 1)
    audience_score = _number(audience[0].get("interestScore")) if audience else 0.0
    insights = [
        {
            "title": "Algorithmic event similarity",
            "description": f"This {category.lower()} event has comparable events with an average similarity score of {round(similar_score, 2)}.",
            "priority": "HIGH" if similar_score >= 0.65 else "MEDIUM",
            "reasonTags": ["Similar events", "Content similarity", "Item similarity"],
        },
        {
            "title": "Recommended audience fit",
            "description": f"Audience insight score is {round(audience_score, 2)} for users connected to {category} and related causes in {city}.",
            "priority": "HIGH" if audience_score >= 0.65 else "MEDIUM",
            "reasonTags": ["Hybrid score", "Audience overlap"],
        },
    ]
    if reviews > 0:
        insights.append({
            "title": "Feedback signal",
            "description": f"This event has {reviews} review{'s' if reviews != 1 else ''} with an average rating of {round(avg_rating, 2)}.",
            "priority": "HIGH" if avg_rating >= 4 else "MEDIUM",
            "reasonTags": ["Popularity signal", "Participant feedback"],
        })
    elif registrations == 0 and favorites == 0:
        insights.append({
            "title": "Early engagement",
            "description": "No engagement has been recorded yet. Audience insights can help you decide where to promote this event.",
            "priority": "MEDIUM",
            "reasonTags": ["Cold-start fallback", "Promotion opportunity"],
        })
    return insights


def recommend_event_improvements(data, organization_id, event_id):
    events = _events(data)
    match = events[events["event_id"].astype(str) == str(event_id)]
    if match.empty:
        return []
    event = match.iloc[0]
    suggestions = []
    description = _text(event.get("description"))
    participants = _number(event.get("participants"))
    favorites = _number(event.get("favorite_count"))
    registrations = _number(event.get("registration_count"))
    avg_rating = _number(event.get("avg_rating"))
    review_count = _number(event.get("review_count"))
    category = _readable(event.get("category"))
    similar = _event_similarity_recommendations(data, event_id, 6)
    similar_events = _events(data).set_index("event_id", drop=False)
    similar_participants = [
        _number(similar_events.loc[str(item.get("eventId"))].get("participants"))
        for item in similar
        if str(item.get("eventId")) in similar_events.index
    ]
    similar_average_participants = sum(similar_participants) / max(1, len(similar_participants))
    average_similarity = sum(_number(item.get("score")) for item in similar) / max(1, len(similar))
    if len(description) < 120:
        suggestions.append({
            "title": "Improve event description",
            "description": "A more detailed description can increase confidence and help recommendations explain the event better.",
            "priority": "HIGH",
            "reasonTags": ["Content clarity", "Recommendation explanation"],
        })
    if similar and average_similarity < 0.45:
        suggestions.append({
            "title": "Strengthen recommendation match",
            "description": "This event has weak similarity to successful events. Add clearer category, audience and activity details.",
            "priority": "MEDIUM",
            "reasonTags": ["Content similarity", "Low recommendation score"],
        })
    if registrations <= 2 and _text(event.get("status")).upper() == "UPCOMING":
        suggestions.append({
            "title": "Promote to a focused audience",
            "description": f"Registrations are still low. Promote this event to users interested in {category}.",
            "priority": "HIGH",
            "reasonTags": ["Audience overlap", "Low participation"],
        })
    if similar_average_participants and participants < similar_average_participants * 0.65:
        suggestions.append({
            "title": "Compare with similar events",
            "description": "Similar benchmark events attracted more participants. Review their titles, descriptions and timing.",
            "priority": "MEDIUM",
            "reasonTags": ["Similar events", "Benchmark comparison"],
        })
    if favorites > participants:
        suggestions.append({
            "title": "Convert saved interest into registrations",
            "description": "Some users saved this event. A clearer call to action may help convert interest into participation.",
            "priority": "MEDIUM",
            "reasonTags": ["Favorites", "Registration conversion"],
        })
    if review_count > 0 and avg_rating <= 3.5:
        suggestions.append({
            "title": "Review participant feedback",
            "description": "Some participants rated this event lower. Use the feedback summary to identify what can be improved.",
            "priority": "MEDIUM",
            "reasonTags": ["Reviews", "Quality improvement"],
        })
    if not suggestions:
        suggestions.append({
            "title": "Create a follow-up opportunity",
            "description": "This event looks complete enough. Consider a follow-up event in the same category after it ends.",
            "priority": "LOW",
            "reasonTags": ["Hybrid score", "Event continuity"],
        })
    return suggestions


def recommend_similar_benchmarks(data, organization_id, event_id, limit=4):
    limit = _safe_limit(limit)
    events = _events(data)
    source_match = events[events["event_id"].astype(str) == str(event_id)]
    if source_match.empty:
        return []
    source = source_match.iloc[0]
    similar = _event_similarity_recommendations(data, event_id, max(limit * 3, limit))
    benchmarks = []
    indexed_events = events.set_index("event_id", drop=False)
    for item in similar:
        candidate_id = str(item.get("eventId"))
        if candidate_id == str(event_id) or candidate_id not in indexed_events.index:
            continue
        candidate = indexed_events.loc[candidate_id]
        tags = list(item.get("reasonTags") or [])
        if _same_city(source.get("organization_city"), candidate.get("organization_city")):
            tags.append("Location context")
        if _number(candidate.get("participants")) > _number(source.get("participants")):
            tags.append("Popularity signal")
        benchmarks.append({
            "eventId": candidate_id,
            "organizationName": _text(candidate.get("organization"), "CauseEase organization"),
            "score": round(_number(item.get("score")), 4),
            "explanation": "Useful benchmark because item/content similarity found it comparable to this event.",
            "reasonTags": list(dict.fromkeys(tags or ["Similar events"])),
        })
    return sorted(benchmarks, key=lambda item: item["score"], reverse=True)[:limit]
