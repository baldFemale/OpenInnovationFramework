"""Time the real hybrid against a matched Python/NumPy implementation, single worker.

Test complete landscapes with five crowds at both endpoints of K for N=14 and N=22.
Only the timing harness substitutes NumPy for the C++ calls. No regression
files are created. Use --repeats 2 to time both implementation orders.
"""
import argparse
from collections import Counter
from itertools import groupby
from statistics import mean
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np

import FullRange as full
from Visibility_extent_onset_selection_regression_full import (
    LANDSCAPES, LANDSCAPE_ID_STRIDE, RESETS, configurations, indexed_configurations,
)


def contributions(states, masks, keys):
    """Same NK entries as FullRange.cpp, vectorized across solutions."""
    x = (states & masks) + keys
    x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
    return ((x ^ (x >> 31)) >> 11).astype(np.float64) * (2.0 ** -53)


def average(rows):
    # Accumulate in the same order as the C++ model, including for perceived ties.
    return rows.cumsum(axis=1)[:, -1] / rows.shape[1]


def local(states, domains, choices, masks, keys, perceived):
    bits = domains[np.arange(len(states)), choices].astype(np.uint64)
    candidate = states ^ (np.uint64(1) << bits)
    values = contributions(candidate[:, None], masks, keys)
    scores = average(np.take_along_axis(values, domains, axis=1))
    better = scores > perceived
    states[better] = candidate[better]
    perceived[better] = scores[better]
    return values, better


class NumpyReference:
    """Drop-in numerical routines so both arms use FullRange.py's draws and outcomes."""

    @staticmethod
    def scan(n, masks, keys, begin, end, resets, best, higher, bounds):
        block = 16384
        for start in range(begin, end, block):
            states = np.arange(start, min(start + block, end), dtype=np.uint64)
            scores = np.zeros(len(states))
            for mask, key in zip(masks, keys):
                scores += contributions(states, mask, key)
            scores /= n
            bounds[0] = min(bounds[0], scores.min())
            bounds[1] = max(bounds[1], scores.max())
            for r in range(resets):
                higher[r] += np.uint64(np.count_nonzero(scores > best[r]))

    @staticmethod
    def search(n, m, breadth, periods, onset, interval, visible, soft, masks, keys,
               domains, choices, orders, states, events, counts, fitness):
        rows = contributions(states[:, None], masks, keys)
        perceived = average(np.take_along_axis(rows, domains, axis=1))
        adopted = 0
        for period in range(1, periods + 1):
            local(states, domains, choices[period - 1], masks, keys, perceived)
            if not visible or period <= onset or (period - onset) % interval:
                continue
            exchange = (period - onset) // interval - 1
            pool = states.copy()
            rows = contributions(pool[:, None], masks, keys)
            scores = average(rows)
            order = orders[exchange]
            if soft:
                order = order[0, np.argsort(-scores[order[0]], kind="stable")]
            for i in range(m):
                peers = order if soft else order[i]
                values = average(rows[peers][:, domains[i]])
                better = np.flatnonzero((peers != i) & (values > perceived[i]))
                if better.size:
                    j = better[0]
                    states[i] = pool[peers[j]]
                    perceived[i] = values[j]
                    events[adopted] = i, states[i]
                    fitness[adopted] = scores[peers[j]]
                    adopted += 1
            counts[exchange] = adopted
        fitness[adopted] = average(contributions(states[:, None], masks, keys)).max()
        return 0

    @staticmethod
    def potential(n, breadth, samples, replications, horizon, masks, keys, domains, events, choices):
        states = events[:, 1].repeat(replications)
        known = domains[events[:, 0]].repeat(replications, axis=0)
        rows = contributions(states[:, None], masks, keys)
        perceived = average(np.take_along_axis(rows, known, axis=1))
        initial = average(rows)
        best = initial.copy()
        for moves in choices.reshape(-1, horizon).T:
            values, better = local(states, known, moves, masks, keys, perceived)
            best[better] = np.maximum(best[better], average(values[better]))
        return (best - initial).cumsum()[-1] / len(states)


def compare(label, task, repeats):
    implementations = {"Python/NumPy": NumpyReference, "Hybrid": full.lib}
    seconds = {name: [] for name in implementations}
    for r in range(repeats):
        results = {}
        names = list(implementations)
        for name in names if r % 2 == 0 else reversed(names):
            with patch.object(full, "lib", implementations[name]):
                start = perf_counter()
                results[name] = task(r)
                seconds[name].append(perf_counter() - start)
        np.testing.assert_equal(results["Python/NumPy"], results["Hybrid"])
    python, hybrid = map(mean, seconds.values())
    print(f"{label} | exact match | Python/NumPy {python:.4f}s | hybrid {hybrid:.4f}s | "
          f"{python / hybrid:.2f}x", flush=True)


def project_runtime(seed, repeats):
    """Time one complete landscape per K, crowd size and interval per repeat."""
    def group(item):
        c = item[1]
        return c["N"], c["K"], c["agent_num"], c["visibility_interval"]

    rng = np.random.default_rng(seed)
    durations = {14: [], 22: []}
    counts = Counter()
    for (n, k, m, interval), conditions in groupby(indexed_configurations(), key=group):
        if n not in durations:
            continue
        cells = list(conditions)
        counts[n] += len(cells)
        for r in range(repeats):
            # Sample from all 337 visibility conditions, including zero extent.
            index, condition = cells[rng.integers(len(cells))]
            start = perf_counter()
            full.run_landscape(condition, seed, index * LANDSCAPE_ID_STRIDE + r, RESETS)
            durations[n].append(perf_counter() - start)
    for n, times in durations.items():
        hours = mean(times) * counts[n] * LANDSCAPES / 3600
        print(f"N={n}: {len(times)} landscapes, {mean(times):.4f}s/landscape, "
              f"{hours:.1f} worker-hours, {hours / 100:.2f}h at ideal 100-worker scaling.")
    print("Excludes file writes, scheduling, worker synchronization and contention.")


def project_scans(seed, repeats):
    """Estimate the cost of scanning alone from full scans at every K."""
    cells = Counter((c["N"], c["K"]) for c in configurations())
    best = np.linspace(.62, .76, RESETS)
    for n in (14, 22):
        total = 0.
        landscapes = 0
        for (dimension, k), count in cells.items():
            if dimension != n:
                continue
            for r in range(repeats):
                rng = np.random.default_rng([seed, n, k, r])
                masks, keys = full.landscape(n, k, rng)
                higher = np.zeros(RESETS, dtype=np.uint64)
                bounds = np.array([1., 0.])
                end = 1 << n
                start = perf_counter()
                full.lib.scan(n, masks, keys, 0, end, RESETS, best, higher, bounds)
                total += (perf_counter() - start) * count * LANDSCAPES / repeats
            landscapes += count * LANDSCAPES
        print(f"N={n} scan-only projection from 2^{n} states per K per repeat: "
              f"{total / landscapes:.6f}s/landscape, {total / 3600:,.2f} single-worker hours. "
              "Excludes search, I/O and scheduling.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rule", choices=["random", "soft"], default="random")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--project-scans", action="store_true", help="Estimate C++ scan time only.")
    modes.add_argument("--project-runtime", action="store_true",
                       help="Estimate full-grid computation including search, continuations and scans.")
    args = parser.parse_args()
    if not 1 <= args.repeats <= LANDSCAPE_ID_STRIDE or args.seed < 0:
        parser.error("Check repetition count and seed.")
    print(f"Single worker, seed {args.seed}, {args.repeats} repetitions. Means exclude build and I/O.")
    with tempfile.TemporaryDirectory() as tmp:
        start = perf_counter()
        library = full.build_library(tmp)
        print(f"One-time C++ compilation: {perf_counter() - start:.3f}s", flush=True)
        full.load_library(library)
        if args.project_scans:
            project_scans(args.seed, args.repeats)
            return
        if args.project_runtime:
            project_runtime(args.seed, args.repeats)
            return

        for n, k in ((14, 7), (14, 13), (22, 11), (22, 21)):
            index, condition = next((i, c) for i, c in indexed_configurations()
                                    if c["N"] == n and c["K"] == k and c["agent_num"] == 100
                                    and c["Extent"] == 1 and c["Onset"] == 0 and c["visibility_interval"] == 10
                                    and c["SelectionRule"] == args.rule)

            def run(r):
                return full.run_landscape(condition, args.seed, index * LANDSCAPE_ID_STRIDE + r, RESETS)

            compare(f"N={n} K={k} {args.rule}, full landscape including {RESETS} crowds", run, args.repeats)


if __name__ == "__main__":
    main()
