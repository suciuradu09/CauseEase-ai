import main


def test_recommendations_endpoint_returns_hybrid_results(monkeypatch, recommendation_dataset):
    monkeypatch.setattr(main, "fetch_recommendation_data", lambda: recommendation_dataset)
    client = main.app.test_client()
    response = client.post("/recommendations", json={"user_id": "u-health", "method": "hybrid", "limit": 3})
    assert response.status_code == 200
    data = response.get_json()
    assert data
    assert data[0]["method"] == "hybrid"
    assert "explanation" in data[0]


def test_recommendations_endpoint_defaults_to_hybrid(monkeypatch, recommendation_dataset):
    monkeypatch.setattr(main, "fetch_recommendation_data", lambda: recommendation_dataset)
    client = main.app.test_client()
    response = client.post("/recommendations", json={"user_id": "u-health", "limit": 3})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload
    assert all(item["method"] == "hybrid" for item in payload)


def test_recommendations_endpoint_routes_selected_method(monkeypatch, recommendation_dataset):
    monkeypatch.setattr(main, "fetch_recommendation_data", lambda: recommendation_dataset)
    calls = {"content": 0}

    def fake_content(*_args, **_kwargs):
        calls["content"] += 1
        return [
            {
                "eventId": "e-health-2",
                "score": 0.91,
                "method": "content_based",
                "similarityMetric": "cosine",
                "explanation": "content",
                "reasonTags": ["Content similarity"],
            }
        ]

    monkeypatch.setattr(main, "recommend_content_based", fake_content)
    client = main.app.test_client()
    response = client.post("/recommendations", json={"user_id": "u-health", "method": "content_based", "limit": 1})
    assert response.status_code == 200
    assert calls["content"] == 1
    assert response.get_json()[0]["method"] == "content_based"


def test_recommendations_endpoint_requires_user_id(monkeypatch, recommendation_dataset):
    monkeypatch.setattr(main, "fetch_recommendation_data", lambda: recommendation_dataset)
    client = main.app.test_client()
    response = client.post("/recommendations", json={"limit": 3})
    assert response.status_code == 400


def test_similar_profile_map_evaluate_and_feedback_endpoints(monkeypatch, recommendation_dataset):
    monkeypatch.setattr(main, "fetch_recommendation_data", lambda: recommendation_dataset)
    client = main.app.test_client()

    similar = client.post("/recommendations/similar", json={"event_id": "e-health-1", "limit": 2})
    assert similar.status_code == 200
    assert all(item["eventId"] != "e-health-1" for item in similar.get_json())

    profile = client.post(
        "/recommendations/profile",
        json={"user_id": "u-health", "profile_user_id": "u-profile", "limit": 2},
    )
    assert profile.status_code == 200
    assert profile.get_json()[0]["explanation"]

    map_response = client.post(
        "/recommendations/map",
        json={"user_id": "u-health", "latitude": 46.7712, "longitude": 23.6236, "radiusKm": 30, "limit": 2},
    )
    assert map_response.status_code == 200
    map_payload = map_response.get_json()
    assert map_payload
    assert map_payload[0]["debug"]["hybridScore"] >= 0
    assert map_payload[0]["debug"]["locationScore"] >= 0
    assert "Hybrid score" in map_payload[0]["reasonTags"]
    assert "Location context" in map_payload[0]["reasonTags"] or "Popularity signal" in map_payload[0]["reasonTags"]

    evaluate = client.post("/recommendations/evaluate", json={"methods": ["hybrid"], "similarities": ["cosine"], "k": 2})
    assert evaluate.status_code == 200
    assert evaluate.get_json()["results"]

    feedback = client.post("/recommendations/feedback", json={"eventId": "e-health-2", "feedbackType": "RELEVANT"})
    assert feedback.status_code == 200
    assert feedback.get_json()["status"] == "received"


def test_organization_recommendation_endpoints(monkeypatch, recommendation_dataset):
    monkeypatch.setattr(main, "fetch_recommendation_data", lambda: recommendation_dataset)
    client = main.app.test_client()

    ideas = client.post("/organization-recommendations/event-ideas", json={"organization_id": "org-ren", "limit": 3})
    assert ideas.status_code == 200
    idea_payload = ideas.get_json()
    assert idea_payload
    assert idea_payload[0]["score"] >= 0
    assert idea_payload[0]["explanation"]
    assert idea_payload[0]["reasonTags"]

    audience = client.post("/organization-recommendations/audience-insights", json={"organization_id": "org-ren", "limit": 2})
    assert audience.status_code == 200
    assert audience.get_json()[0]["segmentName"]

    collaborations = client.post("/organization-recommendations/collaborations", json={"organization_id": "org-ren", "limit": 2})
    assert collaborations.status_code == 200
    assert collaborations.get_json()
    assert collaborations.get_json()[0]["organizationId"] != "org-ren"

    insights = client.post(
        "/organization-recommendations/event-insights",
        json={"organization_id": "org-ren", "event_id": "e-health-1"},
    )
    assert insights.status_code == 200
    assert insights.get_json()[0]["reasonTags"]

    improvements = client.post(
        "/organization-recommendations/event-improvements",
        json={"organization_id": "org-ren", "event_id": "e-health-1"},
    )
    assert improvements.status_code == 200
    assert improvements.get_json()[0]["title"]

    benchmarks = client.post(
        "/organization-recommendations/event-benchmarks",
        json={"organization_id": "org-ren", "event_id": "e-health-1", "limit": 2},
    )
    assert benchmarks.status_code == 200
    assert all(item["eventId"] != "e-health-1" for item in benchmarks.get_json())
