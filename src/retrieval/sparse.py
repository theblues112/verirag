import re
from math import log1p
from functools import lru_cache


def tokenize(text):
    tokens = re.findall(r"\w+(?:\.\w+)*", text.lower())
    return tokens + [part for token in tokens if "." in token for part in token.split(".")]


class Sparse:
    def __init__(self, rows, tokenizer=tokenize, positive_idf=False):
        self.rows = rows
        self.tokenizer = tokenizer
        self.positive_idf = positive_idf
        self.tokens = [self.tokenizer(row["text"]) for row in rows]
        self.index = lru_cache(maxsize=8)(self._build_index)

    def _build_index(self, indices):
        from rank_bm25 import BM25Okapi

        model = BM25Okapi([self.tokens[i] for i in indices], k1=1.5, b=0.75)
        if self.positive_idf:
            frequencies = {}
            for document in model.doc_freqs:
                for token in document:
                    frequencies[token] = frequencies.get(token, 0) + 1
            model.idf = {token: log1p((len(indices) - count + 0.5) / (count + 0.5))
                         for token, count in frequencies.items()}
        return model

    def search(self, query, indices, limit):
        if not indices:
            return []
        scores = self.index(tuple(indices)).get_scores(self.tokenizer(query))
        pairs = [(self.rows[i]["chunk_id"], float(score)) for i, score in zip(indices, scores)]
        return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:limit]
