from similarity import (
    cosine_similarity,
    jaccard_similarity,
    pearson_correlation,
    sanitize_similarity_metric,
    vector_similarity,
)


def test_cosine_similarity_high_for_similar_vectors():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) > 0.99


def test_cosine_similarity_returns_zero_for_zero_vector():
    assert cosine_similarity([0, 0, 0], [1, 2, 3]) == 0.0


def test_pearson_constant_vectors_do_not_crash():
    assert pearson_correlation([1, 1, 1], [2, 2, 2]) == 0.0


def test_jaccard_uses_positive_value_overlap():
    assert jaccard_similarity([1, 0, 1, 0], [1, 1, 0, 0]) == 1 / 3


def test_unknown_similarity_metric_falls_back_to_cosine():
    assert sanitize_similarity_metric("unknown") == "cosine"
    assert vector_similarity([1, 0], [1, 0], "unknown") == 1.0
