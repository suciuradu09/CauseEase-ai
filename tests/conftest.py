import sys
import types
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "sqlalchemy" not in sys.modules:
    sqlalchemy_stub = types.ModuleType("sqlalchemy")
    sqlalchemy_stub.create_engine = lambda *_args, **_kwargs: object()
    sys.modules["sqlalchemy"] = sqlalchemy_stub


@pytest.fixture
def recommendation_dataset():
    events = pd.DataFrame(
        [
            {
                "event_id": "e-health-1",
                "name": "Women Health Workshop",
                "description": "Screening, prevention and early diagnosis education.",
                "address": "Strada Constanta 1, Cluj-Napoca",
                "category": "HEALTH_AWARENESS",
                "latitude": 46.7712,
                "longitude": 23.6236,
                "participants": 34,
                "organization": "RenaissanceFoundation",
                "avg_rating": 4.8,
                "review_count": 12,
                "registration_count": 28,
                "favorite_count": 16,
            },
            {
                "event_id": "e-health-2",
                "name": "Prevention Seminar",
                "description": "Medical prevention seminar for women and families.",
                "address": "Piata Unirii, Cluj-Napoca",
                "category": "HEALTH_AWARENESS",
                "latitude": 46.7701,
                "longitude": 23.5896,
                "participants": 28,
                "organization": "RenaissanceFoundation",
                "avg_rating": 4.6,
                "review_count": 9,
                "registration_count": 24,
                "favorite_count": 14,
            },
            {
                "event_id": "e-edu-1",
                "name": "Educational Seminar for Families",
                "description": "Education and prevention guidance for local families.",
                "address": "Strada Bolyai, Targu Mures",
                "category": "EDUCATIONAL_SEMINAR",
                "latitude": 46.5425,
                "longitude": 24.5575,
                "participants": 20,
                "organization": "Education Partner",
                "avg_rating": 4.4,
                "review_count": 7,
                "registration_count": 18,
                "favorite_count": 10,
            },
            {
                "event_id": "e-vol-1",
                "name": "Volunteer Training",
                "description": "Volunteer day for awareness and community support.",
                "address": "Parcul Central, Cluj-Napoca",
                "category": "VOLUNTEERING",
                "latitude": 46.7699,
                "longitude": 23.5768,
                "participants": 22,
                "organization": "Volunteer Cluj",
                "avg_rating": 4.5,
                "review_count": 8,
                "registration_count": 19,
                "favorite_count": 11,
            },
            {
                "event_id": "e-art-1",
                "name": "Art for Hope Exhibition",
                "description": "Art exhibition for health awareness and fundraising.",
                "address": "Piata Trandafirilor, Targu Mures",
                "category": "ART_EXHIBITION",
                "latitude": 46.5456,
                "longitude": 24.5623,
                "participants": 16,
                "organization": "Art NGO",
                "avg_rating": 4.1,
                "review_count": 4,
                "registration_count": 12,
                "favorite_count": 9,
            },
        ]
    )
    interactions = pd.DataFrame(
        [
            {"user_id": "u-health", "event_id": "e-health-1", "interaction_value": 5, "interaction_type": "REGISTRATION", "rating": 5},
            {"user_id": "u-health", "event_id": "e-edu-1", "interaction_value": 2, "interaction_type": "FAVORITE", "rating": 4},
            {"user_id": "u-similar", "event_id": "e-health-1", "interaction_value": 5, "interaction_type": "REGISTRATION", "rating": 5},
            {"user_id": "u-similar", "event_id": "e-health-2", "interaction_value": 5, "interaction_type": "REGISTRATION", "rating": 5},
            {"user_id": "u-volunteer", "event_id": "e-vol-1", "interaction_value": 5, "interaction_type": "REGISTRATION", "rating": 5},
            {"user_id": "u-volunteer", "event_id": "e-art-1", "interaction_value": 2, "interaction_type": "FAVORITE", "rating": 4},
            {"user_id": "u-profile", "event_id": "e-vol-1", "interaction_value": 5, "interaction_type": "REGISTRATION", "rating": 5},
            {"user_id": "u-profile", "event_id": "e-art-1", "interaction_value": 4, "interaction_type": "REVIEW", "rating": 5},
        ]
    )
    preferences = pd.DataFrame(
        [
            {"user_id": "u-health", "category": "HEALTH_AWARENESS", "weight": 1.0},
            {"user_id": "u-cold", "category": "HEALTH_AWARENESS", "weight": 1.0},
            {"user_id": "u-profile", "category": "VOLUNTEERING", "weight": 1.0},
        ]
    )
    user_profiles = pd.DataFrame(
        [
            {"user_id": "u-health", "city": "Cluj-Napoca", "county": "Cluj", "country": "Romania"},
            {"user_id": "u-cold", "city": "Cluj-Napoca", "county": "Cluj", "country": "Romania"},
            {"user_id": "u-profile", "city": "Targu Mures", "county": "Mures", "country": "Romania"},
        ]
    )
    return {
        "event_metadata": events,
        "interactions": interactions,
        "preferences": preferences,
        "user_profiles": user_profiles,
        "reviews": pd.DataFrame(),
        "registrations": pd.DataFrame(),
        "favorites": pd.DataFrame(),
        "feedback": pd.DataFrame(),
    }
