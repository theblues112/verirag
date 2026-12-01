from collections import defaultdict


def fuse(branches, constant=60, limit=20):
    scores = defaultdict(float)
    for branch in branches:
        for rank, (chunk_id, _) in enumerate(branch, 1):
            scores[chunk_id] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]
