"""Uno's concordance index (Uno et al. 2011), fast enough to bootstrap.

scikit-survival's `concordance_index_ipcw` loops over events in Python: a few seconds per call
on 100,000 items, too slow for 200 bootstrap draws x models x landmarks x folds. This class sorts
once and then scores any bootstrap draw (a count per item) in O(n * BLOCK_SIZE + n_blocks *
n_ranks), about 0.3 s for 100,000 items. With every count = 1 it returns the same number as
scikit-survival (tests/test_signal_check.py), with one exception: estimates are tied in chains
(each within `tied_tol` of the previous one), scikit-survival compares each pair. They differ
only when a chain spans more than `tied_tol`, i.e. estimates ~1e-8 apart.

Pair rules (same as scikit-survival): i is an event with time < tau; j is comparable when
time_j > time_i, or time_j == time_i and j is censored. Concordant when estimate_i > estimate_j;
estimates within `tied_tol` count one half. Each pair is weighted by 1 / G(time_i)^2.
"""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

BLOCK_SIZE = 256
QUERY_CHUNK = 4096


def _dense_ranks(values: FloatArray, tied_tol: float) -> IntArray:
    """0-based ranks; values closer than `tied_tol` to the previous one share its rank."""
    order = np.argsort(values, kind="stable")
    steps = np.diff(values[order]) > tied_tol
    sorted_ranks = np.concatenate([[0], np.cumsum(steps)]).astype(np.int64)
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = sorted_ranks
    return ranks


class UnoConcordance:
    """Sort once, then `score(counts)` for the full sample or any bootstrap draw."""

    def __init__(
        self,
        time: FloatArray,
        event: npt.NDArray[np.bool_],
        estimate: FloatArray,
        inverse_censoring: FloatArray,
        tau: float,
        tied_tol: float = 1e-8,
    ) -> None:
        n = len(time)
        if not (len(event) == len(estimate) == len(inverse_censoring) == n) or n == 0:
            msg = "time, event, estimate and inverse_censoring need the same non-zero length"
            raise ValueError(msg)
        # sort by time; at equal times events come before censored items
        censored = (~event).astype(np.int64)
        self._order = np.lexsort((censored, time))
        time_rank = np.unique(time, return_inverse=True)[1].astype(np.int64)
        key = 2 * time_rank + censored
        sorted_key = key[self._order]
        self._rank = _dense_ranks(estimate, tied_tol)
        self._n_ranks = int(self._rank.max()) + 1
        self._sorted_rank = self._rank[self._order]
        self._n = n

        weight = np.where(event & (time < tau), np.square(inverse_censoring), 0.0)
        queries = np.flatnonzero(weight > 0)
        if len(queries) == 0:
            msg = "no event before tau: Uno's C is undefined"
            raise ValueError(msg)
        self._queries = queries
        self._query_weight = weight[queries]
        self._query_rank = self._rank[queries]
        # first sorted position comparable to each event: past its own time's events
        self._start = np.searchsorted(sorted_key, 2 * time_rank[queries], side="right")
        n_blocks = -(-n // BLOCK_SIZE)
        # first block boundary at or after the start; positions before it are counted one by one
        self._boundary_block = np.minimum(-(-self._start // BLOCK_SIZE), n_blocks)
        self._n_blocks = n_blocks
        by_block = np.argsort(self._boundary_block, kind="stable")
        self._by_block = by_block
        self._block_starts = np.searchsorted(
            self._boundary_block[by_block], np.arange(n_blocks + 2), side="left"
        )

    def score(self, counts: npt.NDArray[np.int64] | None = None) -> float:
        """Uno's C with each item counted `counts[i]` times (None = once each)."""
        n = self._n
        weights = np.ones(n) if counts is None else counts.astype(np.float64)
        sorted_weight = weights[self._order]

        n_q = len(self._queries)
        below = np.zeros(n_q)
        equal = np.zeros(n_q)
        total = np.zeros(n_q)

        # whole blocks: walk from the last block down, keeping a histogram over estimate ranks
        histogram = np.zeros(self._n_ranks)
        running_total = 0.0
        for block in range(self._n_blocks, -1, -1):
            if block < self._n_blocks:
                lo, hi = block * BLOCK_SIZE, min((block + 1) * BLOCK_SIZE, n)
                np.add.at(histogram, self._sorted_rank[lo:hi], sorted_weight[lo:hi])
                running_total += float(sorted_weight[lo:hi].sum())
            members = self._by_block[self._block_starts[block] : self._block_starts[block + 1]]
            if len(members) == 0:
                continue
            ranks = self._query_rank[members]
            cumulative = np.concatenate([[0.0], np.cumsum(histogram)])
            below[members] = cumulative[ranks]
            equal[members] = histogram[ranks]
            total[members] = running_total

        # the few positions between each start and its block boundary
        offsets = np.arange(BLOCK_SIZE)
        for lo in range(0, n_q, QUERY_CHUNK):
            chunk = slice(lo, min(lo + QUERY_CHUNK, n_q))
            start = self._start[chunk]
            stop = np.minimum(self._boundary_block[chunk] * BLOCK_SIZE, n)
            positions = start[:, None] + offsets[None, :]
            inside = positions < stop[:, None]
            positions = np.where(inside, positions, 0)
            w = np.where(inside, sorted_weight[positions], 0.0)
            r = self._sorted_rank[positions]
            q_rank = self._query_rank[chunk][:, None]
            below[chunk] += (w * (r < q_rank)).sum(axis=1)
            equal[chunk] += (w * (r == q_rank)).sum(axis=1)
            total[chunk] += w.sum(axis=1)

        query_weight = self._query_weight * weights[self._queries]
        denominator = float((query_weight * total).sum())
        if denominator == 0:
            msg = "no comparable pairs in this sample"
            raise ValueError(msg)
        return float((query_weight * (below + 0.5 * equal)).sum()) / denominator
