from math import log2
from statistics import median

LABELS = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT", "CONFLICTING")


def mean(values):
    return sum(values) / len(values) if values else None


def retrieval_metrics(found, gold, k):
    relevant = [index for index, cid in enumerate(found[:k], 1) if cid in gold]
    dcg = sum(1 / log2(index + 1) for index in relevant)
    ideal = sum(1 / log2(index + 1) for index in range(1, min(k, len(gold)) + 1))
    return {"recall": len(relevant) / len(gold), "hit": int(bool(relevant)),
            "mrr": 1 / relevant[0] if relevant else 0, "ndcg": dcg / ideal}


def classification(pairs):
    matrix = {gold: dict.fromkeys(LABELS, 0) for gold in LABELS}
    for gold, prediction in pairs:
        matrix[gold][prediction] += 1
    f1 = []
    for label in LABELS:
        true = matrix[label][label]
        denominator = sum(matrix[label].values()) + sum(row[label] for row in matrix.values())
        f1.append(2 * true / denominator if denominator else 0.0)
    return {"macro_f1": mean(f1), "confusion": matrix, "count": len(pairs)}


def latency(values):
    values = sorted(values)
    cutoff = 0.95 * (len(values) - 1)
    left = int(cutoff)
    right = min(left + 1, len(values) - 1)
    return {"median": median(values), "p95": values[left] + (values[right] - values[left]) * (cutoff - left)}
