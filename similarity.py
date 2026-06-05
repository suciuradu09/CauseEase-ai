import numpy as np


SUPPORTED_SIMILARITIES = {"cosine", "pearson", "jaccard"}


def sanitize_similarity_metric(metric):
    value = str(metric or "cosine").strip().lower()
    if value in {"pearson_correlation", "correlation"}:
        value = "pearson"
    if value not in SUPPORTED_SIMILARITIES:
        value = "cosine"
    return value


def _as_vector(values):
    return np.asarray(values, dtype=float).reshape(-1)


def cosine_similarity(a, b):
    a = _as_vector(a)
    b = _as_vector(b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def pearson_correlation(a, b):
    a = _as_vector(a)
    b = _as_vector(b)
    if a.size == 0 or b.size == 0 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def jaccard_similarity(a, b):
    a = _as_vector(a)
    b = _as_vector(b)
    a_set = set(np.where(a > 0)[0])
    b_set = set(np.where(b > 0)[0])
    union = a_set | b_set
    if not union:
        return 0.0
    return float(len(a_set & b_set) / len(union))


def vector_similarity(a, b, metric="cosine"):
    metric = sanitize_similarity_metric(metric)
    if metric == "pearson":
        return pearson_correlation(a, b)
    if metric == "jaccard":
        return jaccard_similarity(a, b)
    return cosine_similarity(a, b)


def similarities_to_matrix(vector, matrix, metric="cosine"):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.size == 0:
        return np.array([])
    return np.array([vector_similarity(vector, row, metric) for row in matrix])
