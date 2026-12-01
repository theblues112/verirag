import re
from functools import lru_cache


def tokenize(text):
    tokens = re.findall(r"\w+(?:\.\w+)*", text.lower())
    return tokens + [part for token in tokens if "." in token for part in token.split(".")]


class Sparse:
    def __init__(self, rows):
        self.rows = rows
        self.tokens = [tokenize(row["text"]) for row in rows]

    @lru_cache(maxsize=8)
    def index(self, indices):
        from rank_bm25 import BM25Okapi

        return BM25Okapi([self.tokens[i] for i in indices], k1=1.5, b=0.75)

    def search(self, query, indices, limit):
        if not indices:
            return []
        scores = self.index(tuple(indices)).get_scores(tokenize(query))
        pairs = [(self.rows[i]["chunk_id"], float(score)) for i, score in zip(indices, scores)]
        return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:limit]
