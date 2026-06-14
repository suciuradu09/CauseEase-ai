import organization_recommendations as orgrec


def test_event_ideas_reuse_hybrid_recommendations(monkeypatch, recommendation_dataset):
    calls = {"hybrid": 0}

    def fake_hybrid(*_args, **_kwargs):
        calls["hybrid"] += 1
        return [
            {
                "eventId": "e-vol-1",
                "score": 0.9,
                "method": "hybrid",
                "similarityMetric": "cosine",
                "explanation": "Hybrid recommendation.",
                "reasonTags": [],
            }
        ]

    monkeypatch.setattr(orgrec, "recommend_hybrid", fake_hybrid)

    ideas = orgrec.recommend_event_ideas(recommendation_dataset, "org-ren", 3)

    assert calls["hybrid"] == 1
    assert ideas
    assert ideas[0]["category"] == "Volunteering"
    assert "Hybrid score" in ideas[0]["reasonTags"]


def test_benchmarks_reuse_similar_event_recommender(monkeypatch, recommendation_dataset):
    calls = {"similar": 0}

    def fake_similar(event_id, *_args, **_kwargs):
        calls["similar"] += 1
        assert event_id == "e-health-1"
        return [
            {
                "eventId": "e-health-2",
                "score": 0.88,
                "method": "item_collaborative",
                "similarityMetric": "cosine",
                "explanation": "Similar event.",
                "reasonTags": ["Similar events", "Content similarity"],
            }
        ]

    monkeypatch.setattr(orgrec, "recommend_similar_events", fake_similar)

    benchmarks = orgrec.recommend_similar_benchmarks(recommendation_dataset, "org-ren", "e-health-1", 2)

    assert calls["similar"] == 1
    assert benchmarks == [
        {
            "eventId": "e-health-2",
            "organizationName": "RenaissanceFoundation",
            "score": 0.88,
            "explanation": "Useful benchmark because item/content similarity found it comparable to this event.",
            "reasonTags": ["Similar events", "Content similarity", "Location context"],
        }
    ]


def test_collaborations_use_organization_content_similarity(monkeypatch, recommendation_dataset):
    calls = {"similarity": 0}

    def fake_similarity(data, organization_id, event_id=None):
        calls["similarity"] += 1
        assert organization_id == "org-ren"
        assert event_id is None
        return {"org-vol": 0.95}

    monkeypatch.setattr(orgrec, "_organization_similarity_scores", fake_similarity)

    collaborations = orgrec.recommend_collaborations(recommendation_dataset, "org-ren", None, 3)

    assert calls["similarity"] == 1
    assert collaborations
    assert collaborations[0]["organizationId"] == "org-vol"
    assert "Content similarity" in collaborations[0]["reasonTags"]


def test_organization_recommendations_normalize_numeric_event_categories(recommendation_dataset):
    data = {key: value.copy() for key, value in recommendation_dataset.items()}
    data["event_metadata"].loc[data["event_metadata"]["event_id"] == "e-vol-1", "category"] = "2"
    data["organizations"].loc[data["organizations"]["organization_id"] == "org-ren", "domains"] = "2,3,14"

    ideas = orgrec.recommend_event_ideas(data, "org-ren", 3)
    audience = orgrec.recommend_audience_insights(data, "org-ren", None, 2)

    assert ideas
    assert all(not item["category"].isdigit() for item in ideas)
    assert all("Create a 2 Event" not in item["suggestedTitle"] for item in ideas)
    assert audience
    assert all(" + ".join(item["categories"]) != "2 + 3 + 14" for item in audience)


def test_event_audience_fit_does_not_inherit_unrelated_organization_wide_demand(monkeypatch, recommendation_dataset):
    data = {key: value.copy() for key, value in recommendation_dataset.items()}
    other_event = data["event_metadata"].iloc[0].copy()
    other_event["event_id"] = "e-other-1"
    other_event["organization_id"] = "org-ren"
    other_event["name"] = "Generic Community Activity"
    other_event["category"] = "OTHER"
    data["event_metadata"].loc[len(data["event_metadata"])] = other_event

    monkeypatch.setattr(
        orgrec,
        "_category_relevance_scores",
        lambda *_args, **_kwargs: ({"VOLUNTEERING": 1.0, "OTHER": 0.1}, {}, []),
    )
    monkeypatch.setattr(orgrec, "_event_similarity_recommendations", lambda *_args, **_kwargs: [])

    audience = orgrec.recommend_audience_insights(data, "org-ren", "e-other-1", 1)

    assert audience
    assert audience[0]["interestScore"] < 0.5
    assert audience[0]["categories"] == ["Other"]
