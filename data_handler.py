import logging

import pandas as pd

from config import engine
from data_preprocessing import normalize_category


def _safe_read_sql(query, columns):
    try:
        return pd.read_sql(query, engine)
    except Exception as exc:
        logging.warning("Could not read recommendation data: %s", exc)
        return pd.DataFrame(columns=columns)


def _concat_interaction_frames(frames, columns):
    cleaned_frames = []
    for frame in frames:
        if frame is None or frame.empty:
            continue
        normalized = frame.reindex(columns=columns)
        cleaned_frames.append(normalized.dropna(axis=1, how="all"))

    if not cleaned_frames:
        return pd.DataFrame(columns=columns)

    return pd.concat(cleaned_frames, ignore_index=True).reindex(columns=columns)


def _normalize_domain_list(value):
    raw = "" if value is None else str(value)
    if not raw.strip():
        return ""
    cleaned = raw.replace("[", ",").replace("]", ",").replace("{", ",").replace("}", ",")
    cleaned = cleaned.replace(";", ",")
    normalized = [
        normalize_category(item)
        for item in cleaned.split(",")
        if str(item).strip()
    ]
    return ",".join(dict.fromkeys(normalized))


def fetch_recommendation_data():
    reviews_df = _safe_read_sql(
        """
        SELECT
            user_id::text,
            event_id::text,
            CASE
                WHEN rating >= 4 THEN 4.0
                WHEN rating = 3 THEN 2.0
                WHEN rating > 0 THEN -1.0
                ELSE 0.0
            END AS interaction_value,
            'REVIEW' AS interaction_type,
            rating::float AS rating
        FROM review
        """,
        ["user_id", "event_id", "interaction_value", "interaction_type", "rating"],
    )
    registrations_df = _safe_read_sql(
        """
        SELECT
            user_id::text,
            event_id::text,
            3.0 AS interaction_value,
            'REGISTRATION' AS interaction_type,
            NULL::float AS rating
        FROM registration
        """,
        ["user_id", "event_id", "interaction_value", "interaction_type", "rating"],
    )
    favorites_df = _safe_read_sql(
        """
        SELECT
            user_id::text,
            event_id::text,
            2.5 AS interaction_value,
            'FAVORITE' AS interaction_type,
            NULL::float AS rating
        FROM user_favorite
        """,
        ["user_id", "event_id", "interaction_value", "interaction_type", "rating"],
    )
    event_metadata_df = _safe_read_sql(
        """
        SELECT
            e.id::text AS event_id,
            e.organization_id::text AS organization_id,
            COALESCE(e.name, '') AS name,
            COALESCE(e.description, '') AS description,
            COALESCE(e.address, '') AS address,
            COALESCE(CAST(e.category AS text), 'OTHER') AS category,
            COALESCE(CAST(e.status AS text), '') AS status,
            COALESCE(e.latitude, '') AS latitude,
            COALESCE(e.longitude, '') AS longitude,
            COALESCE(e.participants, '0') AS participants,
            COALESCE(o.name, '') AS organization,
            COALESCE(o.city, '') AS organization_city,
            COALESCE(AVG(r.rating), 0) AS avg_rating,
            COUNT(DISTINCT r.id) AS review_count,
            COUNT(DISTINCT reg.id) AS registration_count,
            COUNT(DISTINCT fav.id) AS favorite_count
        FROM event e
        LEFT JOIN organization o ON o.id = e.organization_id
        LEFT JOIN review r ON r.event_id = e.id
        LEFT JOIN registration reg ON reg.event_id = e.id
        LEFT JOIN user_favorite fav ON fav.event_id = e.id
        GROUP BY e.id, o.name, o.city
        """,
        [
            "event_id",
            "organization_id",
            "name",
            "description",
            "address",
            "category",
            "status",
            "latitude",
            "longitude",
            "participants",
            "organization",
            "organization_city",
            "avg_rating",
            "review_count",
            "registration_count",
            "favorite_count",
        ],
    )
    preferences_df = _safe_read_sql(
        """
        SELECT
            user_id::text,
            category,
            COALESCE(weight, 1.0) AS weight
        FROM user_preference
        """,
        ["user_id", "category", "weight"],
    )
    feedback_df = _safe_read_sql(
        """
        SELECT
            user_id::text,
            event_id::text,
            feedback_type,
            recommendation_method,
            similarity_metric,
            created
        FROM recommendation_feedback
        """,
        [
            "user_id",
            "event_id",
            "feedback_type",
            "recommendation_method",
            "similarity_metric",
            "created",
        ],
    )
    user_profiles_df = _safe_read_sql(
        """
        SELECT
            id::text AS user_id,
            COALESCE(city, '') AS city,
            COALESCE(county, '') AS county,
            COALESCE(country, '') AS country
        FROM user_account
        """,
        ["user_id", "city", "county", "country"],
    )
    organizations_df = _safe_read_sql(
        """
        SELECT
            id::text AS organization_id,
            COALESCE(name, '') AS name,
            COALESCE(email, '') AS email,
            COALESCE(description, '') AS description,
            COALESCE(city, '') AS city,
            COALESCE(county, '') AS county,
            COALESCE(country, '') AS country,
            COALESCE(CAST(domains AS text), '') AS domains
        FROM organization
        """,
        ["organization_id", "name", "email", "description", "city", "county", "country", "domains"],
    )

    if "category" in event_metadata_df.columns:
        event_metadata_df["category"] = event_metadata_df["category"].apply(normalize_category)
    if "category" in preferences_df.columns:
        preferences_df["category"] = preferences_df["category"].apply(normalize_category)
    if "domains" in organizations_df.columns:
        organizations_df["domains"] = organizations_df["domains"].apply(_normalize_domain_list)

    interaction_columns = ["user_id", "event_id", "interaction_value", "interaction_type", "rating"]
    interactions_df = _concat_interaction_frames(
        [reviews_df, registrations_df, favorites_df],
        interaction_columns,
    )
    return {
        "reviews": reviews_df,
        "registrations": registrations_df,
        "favorites": favorites_df,
        "interactions": interactions_df,
        "event_metadata": event_metadata_df,
        "preferences": preferences_df,
        "feedback": feedback_df,
        "user_profiles": user_profiles_df,
        "organizations": organizations_df,
    }


def fetch_data():
    data = fetch_recommendation_data()
    return data["reviews"], data["registrations"], data["favorites"], data["event_metadata"]
