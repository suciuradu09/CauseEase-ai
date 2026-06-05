from evaluation import evaluate_recommendations


def test_evaluation_metrics_are_numeric_and_bounded(recommendation_dataset):
    result = evaluate_recommendations(
        recommendation_dataset,
        methods=["content_based", "user_collaborative", "item_collaborative", "hybrid"],
        similarities=["cosine", "pearson", "jaccard"],
        k=3,
        max_users=4,
    )
    assert result["k"] == 3
    assert len(result["results"]) == 12
    for row in result["results"]:
        for metric in ["precisionAtK", "recallAtK", "f1Score", "diversity", "coverage"]:
            assert 0.0 <= row[metric] <= 1.0
        assert row["mae"] >= 0.0
        assert row["rmse"] >= 0.0


def test_evaluation_handles_tiny_dataset_with_sample_fallback(recommendation_dataset):
    tiny = recommendation_dataset.copy()
    tiny["interactions"] = tiny["interactions"].iloc[0:0]
    result = evaluate_recommendations(tiny, methods=["hybrid"], similarities=["cosine"], k=2)
    assert result["generatedDataUsed"] is True
    assert result["results"]
