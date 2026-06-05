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
    assert map_response.get_json()

    evaluate = client.post("/recommendations/evaluate", json={"methods": ["hybrid"], "similarities": ["cosine"], "k": 2})
    assert evaluate.status_code == 200
    assert evaluate.get_json()["results"]

    feedback = client.post("/recommendations/feedback", json={"eventId": "e-health-2", "feedbackType": "RELEVANT"})
    assert feedback.status_code == 200
    assert feedback.get_json()["status"] == "received"
