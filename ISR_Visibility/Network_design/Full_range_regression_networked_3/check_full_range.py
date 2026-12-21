"""Compare small exhaustive landscapes and matched draws with the original Python model."""
import tempfile
from collections import Counter
from unittest.mock import patch

import numpy as np

import FullRange as full
from Visibility_extent_onset_selection_regression import Crowd, Landscape, exchange_visible_solutions
from Visibility_extent_onset_selection_regression_full import (
    LANDSCAPES, RESETS, PERIODS, indexed_configurations,
)


def contribution(state, mask, key):
    # Independent scalar implementation of the keyed NK table used in FullRange.cpp.
    limit = (1 << 64) - 1
    x = (int(key) + (state & int(mask))) & limit
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & limit
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & limit
    return ((x ^ (x >> 31)) >> 11) / (1 << 53)


def reference_landscape(masks, keys, K):
    # Materialize those exact tables, then use Landscape.py's own normalization and ranks.
    class Reference(Landscape):
        def create_IM(self):
            self.dependency_map = [[j for j in range(self.N) if i != j and (int(mask) >> j) & 1]
                                   for i, mask in enumerate(masks)]

        def create_fitness_configuration(self):
            self.FC = []
            for i, others in enumerate(self.dependency_map):
                assert len(others) == K
                row = []
                for column in range(1 << (K + 1)):
                    state = sum(((column >> (K - p)) & 1) << j for p, j in enumerate([i] + others))
                    row.append(contribution(state, masks[i], keys[i]))
                self.FC.append(row)

    return Reference(len(masks), K)


def check_scan_blocks():
    """Exercise aligned blocks, partial edges and 36-bit state IDs against scalar Python."""
    for k in (18, 35):
        masks, keys = full.landscape(36, k, np.random.default_rng(716))
        if k == 18:
            # Include a row whose value is constant throughout each 2^11 block.
            masks[35] = ((1 << 19) - 1) << 17
        end = (1 << 36) - 27
        begin = end - 8192
        scores = np.array([sum(contribution(x, mask, key) for mask, key in zip(masks, keys)) / 36
                           for x in range(begin, end)])
        best = np.array([scores.min(), scores.max(), scores[42], scores[42], scores[3000]])
        higher = np.full(len(best), 1 << 33, dtype=np.uint64)
        bounds = np.array([1., 0.])
        full.lib.scan(36, masks, keys, begin, end, len(best), best, higher, bounds)
        np.testing.assert_array_equal(bounds, [scores.min(), scores.max()])
        np.testing.assert_array_equal(higher, (1 << 33) + (scores[:, None] > best).sum(axis=0))


def check_crowd(extent, rule, onset, K):
    n, m, breadth, periods, interval = 7, 20, 4, 23, 4
    masks, keys = full.landscape(n, K, np.random.default_rng(722))
    ref = reference_landscape(masks, keys, K)
    condition = dict(N=n, K=K, agent_num=m, knowledge_breadth=breadth, search_iteration=periods,
                     generative_horizon=30, generative_replications=50, generative_sample_percent=10,
                     visibility_interval=interval, Extent=extent, Onset=onset, SelectionRule=rule)
    actual = full.search_crowd(condition, masks, keys, np.random.default_rng(23),
                               np.random.default_rng(456))

    # Replay the same solver assignments, local moves and screening permutations.
    rng = np.random.default_rng(23)
    states = rng.integers(1 << n, size=m, dtype=np.uint64)
    domains = rng.permuted(np.broadcast_to(np.arange(n, dtype=np.int32), (m, n)), axis=1)[:, :breadth]
    draws = rng.integers(breadth, size=(periods, m), dtype=np.int32)
    visible = rng.choice(m, round(extent * m), replace=False).astype(np.int32)
    exchanges = 0 if onset is None else (periods - onset) // interval
    orders = np.broadcast_to(visible, (exchanges, 1 if rule == "soft" else m, len(visible))).copy()
    if exchanges:
        rng.permuted(orders, axis=2, out=orders)
    crowd = Crowd(n, m, breadth, ref, generative_sample_size=m * periods)
    for i, agent in enumerate(crowd.agents):
        agent.knowledge_domain = domains[i].tolist()
        agent.state = list(f"{states[i]:0{n}b}"[::-1])
        agent.visibility_status = i in visible
        agent.fitness = ref.query_fitness(agent.state)
        agent.cog_fitness = ref.query_scoped_fitness(agent.state, agent.knowledge_domain)

    choices = iter(domains[np.arange(m), draws].flat)
    trajectory = []
    with patch.object(np.random, "choice", lambda domain: next(choices)):
        for t in range(1, periods + 1):
            crowd.search()
            if onset is None or t <= onset or (t - onset) % interval:
                continue
            order = iter(np.searchsorted(np.sort(visible), orders[len(trajectory)]))

            def shuffle(snapshot):
                snapshot[:] = [snapshot[i] for i in next(order)]

            with patch.object(np.random, "permutation", lambda size: next(order)), \
                    patch.object(np.random, "shuffle", shuffle):
                exchange_visible_solutions(crowd, rule)
            history = crowd.adopted_solution_fitness_history
            trajectory.append(np.mean(history) if history else np.nan)

    history = crowd.adopted_solution_fitness_history
    assert len(history) == actual["adoption_count"]
    assert crowd.unique_solution_count() == actual["unique_solution_count"]
    size = (len(history) + 9) // 10
    assert size == actual["generative_sample_size"]
    measurement = np.random.default_rng(456)
    expected_gain = np.nan
    if size:
        events = [crowd.generative_samples[i] for i in measurement.choice(len(history), size, replace=False)]
        moves = measurement.integers(breadth, size=(size, 50, 30), dtype=np.int32)
        indices = iter(moves.flat)

        class Replay:
            def choice(self, domain):
                return domain[next(indices)]

        expected_gain = np.mean([agent.estimate_generative_potential(state, 30, 50, Replay())
                                 for agent, state in events])

    best = actual["breakthrough_fitness"]
    low, high, ranks = full.exact_statistics(masks, keys, [best, best, ref.max_normalizer], threads=3)
    assert ranks.tolist() == [min(ref.query_fitness_rank(a.state) for a in crowd.agents)] * 2 + [1]
    np.testing.assert_allclose([low, high], [ref.min_normalizer, ref.max_normalizer], rtol=0, atol=1e-14)
    span = high - low
    observed = [(best - low) / span, actual["pairwise_diversity"], actual["generative_potential"] / span,
                (actual["adopted_solution_fitness"] - low) / span]
    expected = [max(a.fitness for a in crowd.agents), crowd.calculate_pairwise_solution_distance(),
                expected_gain, np.mean(history) if history else np.nan]
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)
    series = np.asarray(actual["adopted_solution_fitness_across_time"])
    np.testing.assert_allclose((series - low) / span, trajectory, rtol=0, atol=1e-12)


if __name__ == "__main__":
    counts = Counter()
    ids = set()
    assert (LANDSCAPES, RESETS, PERIODS) == (100, 5, 300)
    for index, c in indexed_configurations():
        assert 2 * c["knowledge_breadth"] == c["N"]
        assert index not in ids
        ids.add(index)
        counts[c["N"], c["K"]] += 1
    assert counts == {(n, k): 3033 for n in (14, 18, 22) for k in range(n // 2, n)}
    with tempfile.TemporaryDirectory() as tmp:
        full.load_library(full.build_library(tmp))
        check_scan_blocks()
        for K in (4, 6):
            for treatment in [(0., "none", None), (.5, "random", 0), (1., "soft", 3),
                              (1., "random", 3), (.1, "soft", 19), (.5, "soft", 20)]:
                check_crowd(*treatment, K)
    print("Passed design counts, exact rank, normalization, search, trajectories and continuation checks.")
