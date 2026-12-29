"""Similarity-aware grouping of CDR3 sequences for leak-free train/test splits.

Public TCR repertoires contain large numbers of near-identical CDR3s. Splitting
them at random puts near-duplicates on both sides of the split, so held-out
metrics measure memorisation rather than generalisation. Grouping sequences into
similarity clusters and splitting whole clusters avoids that.
"""


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def cluster_by_edit_distance(sequences):
    """
    Cluster sequences linked by edit distance <= 1 (transitively).

    Uses the deletion-neighbourhood trick: two strings are within one edit if
    and only if they share a variant with one character removed. That makes this
    O(n * L) rather than the O(n^2) of all-pairs comparison, which matters at
    repertoire scale.

    Returns a list of integer cluster labels aligned with `sequences`.
    """
    seqs = [str(s) for s in sequences]
    n = len(seqs)
    if n == 0:
        return []

    uf = _UnionFind(n)

    # Each sequence is indexed under itself and under every variant with one
    # character deleted. Two sequences within one edit always share at least
    # one such key: identical strings share the whole sequence, substitutions
    # share the variant at the differing position, and an indel pair matches the
    # shorter string against a deletion variant of the longer one.
    buckets = {}
    for i, s in enumerate(seqs):
        keys = [s]
        keys.extend(s[:k] + s[k + 1:] for k in range(len(s)))
        for key in keys:
            if key in buckets:
                uf.union(buckets[key], i)
            else:
                buckets[key] = i

    roots = {}
    labels = []
    for i in range(n):
        r = uf.find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels.append(roots[r])
    return labels


def grouping_summary(labels):
    from collections import Counter
    counts = Counter(labels)
    return {
        "n_sequences": len(labels),
        "n_clusters": len(counts),
        "largest_cluster": max(counts.values()) if counts else 0,
        "singletons": sum(1 for c in counts.values() if c == 1),
    }


def dominant_family_fraction(sequences):
    """
    Share of the distinct sequences that fall in the largest edit-distance-1
    component, or None for an empty input.

    Repertoires converge on shared motifs but stay diverse, so their largest
    such component covers a few percent of the unique CDR3s. A set produced by
    mutating one receptor residue by residue collapses into a single component
    covering most of them. That gap is what tells a designed variant library
    apart from sequences collected from donors, and it decides whether a
    binder/non-binder model is separating binding from provenance.
    """
    seqs = list(dict.fromkeys(str(s) for s in sequences))
    if not seqs:
        return None
    summary = grouping_summary(cluster_by_edit_distance(seqs))
    return summary["largest_cluster"] / summary["n_sequences"]


def make_groups(sequences, mode="cdr3", max_cluster_fraction=0.5):
    """
    Produce split groups for a leak-free evaluation.

    mode="cdr3"       group identical CDR3s. Removes exact-duplicate leakage,
                      which is the dominant effect in public repertoire data.
    mode="similarity" additionally merge sequences within one edit. Stricter,
                      but single-linkage chaining can absorb most of a
                      repertoire into one component; if the largest cluster
                      exceeds `max_cluster_fraction` of the data the split
                      would be unusable, so this falls back to "cdr3" and says
                      so in the returned note.

    Returns (labels, info).
    """
    seqs = [str(s) for s in sequences]
    if mode not in ("cdr3", "similarity"):
        raise ValueError(f"Unknown grouping mode: {mode!r}")

    if mode == "cdr3":
        seen = {}
        labels = []
        for s in seqs:
            if s not in seen:
                seen[s] = len(seen)
            labels.append(seen[s])
        info = dict(grouping_summary(labels), mode="cdr3", fell_back=False)
        return labels, info

    labels = cluster_by_edit_distance(seqs)
    summary = grouping_summary(labels)
    if seqs and summary["largest_cluster"] > max_cluster_fraction * len(seqs):
        fallback, info = make_groups(seqs, mode="cdr3")
        info["fell_back"] = True
        info["note"] = (
            f"similarity clustering produced one component covering "
            f"{summary['largest_cluster']}/{len(seqs)} sequences "
            f"({summary['largest_cluster'] / len(seqs):.0%}), too large to split "
            f"on; grouped by exact CDR3 instead"
        )
        return fallback, info

    info = dict(summary, mode="similarity", fell_back=False)
    return labels, info
