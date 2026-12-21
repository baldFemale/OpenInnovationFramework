"""Bounded-memory NK simulation for the full-range visibility regression."""

import ctypes as ct
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def build_library(directory):
    source = Path(__file__).resolve().with_suffix(".cpp")
    library = Path(directory).resolve() / "FullRange.so"
    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    native = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", native,
                    "-ffp-contract=off", "-fPIC", shared, str(source), "-o", str(library)],
                   check=True)
    return str(library)


def load_library(path):
    global lib
    lib = ct.CDLL(path)
    word = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
    index = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.search.argtypes = [ct.c_int] * 8 + [word, word, index, index, index, word, word, index, real]
    lib.search.restype = ct.c_int
    lib.potential.argtypes = [ct.c_int] * 5 + [word, word, index, word, index]
    lib.potential.restype = ct.c_double
    lib.scan.argtypes = [ct.c_int, word, word, ct.c_uint64, ct.c_uint64, ct.c_int, real, word, real]
    lib.scan.restype = None


def landscape(N, K, rng):
    """Uniformly choose K other dimensions per row. Bit i denotes dimension i."""
    if not 1 <= N <= 36 or not 0 <= K < N:
        raise ValueError("Expected 1 <= N <= 36 and 0 <= K < N.")
    masks = np.empty(N, dtype=np.uint64)
    for i in range(N):
        others = rng.choice(N - 1, K, replace=False)
        masks[i] = (1 << i) | sum(1 << int(j) for j in others + (others >= i))
    # One independent random key per row replaces a table of 2**(K+1) draws.
    return masks, rng.bit_generator.random_raw(N)


def exact_statistics(masks, keys, best, threads=1):
    """Full-space extrema and competition ranks. Split one scan for small pilots."""
    N = len(masks)
    best = np.asarray(best, dtype=np.float64, order="C")

    def scan(part):
        begin, end = ((1 << N) * i // threads for i in (part, part + 1))
        higher = np.zeros(len(best), dtype=np.uint64)
        bounds = np.array([1., 0.])
        lib.scan(N, masks, keys, begin, end, len(best), best, higher, bounds)
        return higher, bounds

    if threads == 1:
        higher, (low, high) = scan(0)
    else:
        with ThreadPoolExecutor(threads) as pool:
            counts, bounds = zip(*pool.map(scan, range(threads)))
        higher = np.sum(counts, axis=0)
        low, high = min(b[0] for b in bounds), max(b[1] for b in bounds)
    if not low < high or np.any(best < low) or np.any(best > high):
        raise RuntimeError("Invalid landscape bounds or final fitness.")
    return low, high, higher + 1


def search_crowd(condition, masks, keys, rng, measurement):
    """Return raw outcomes. Apply the landscape's common normalization after all resets."""
    N, m = condition["N"], condition["agent_num"]
    breadth, periods = condition["knowledge_breadth"], condition["search_iteration"]
    onset, interval = condition["Onset"], condition["visibility_interval"]
    horizon = condition["generative_horizon"]
    replications = condition["generative_replications"]
    percent = condition["generative_sample_percent"]
    rule = condition["SelectionRule"]
    soft = rule == "soft"
    visible_num = round(condition["Extent"] * m)
    if (len(masks) != N or len(keys) != N or not 1 <= breadth <= N or m < 2
            or not 0 <= visible_num <= m or bool(visible_num) != (onset is not None)
            or rule not in (("random", "soft") if visible_num else ("none",))
            or not isinstance(percent, int) or not 1 <= percent <= 100
            or interval <= 0 or not 0 <= (onset or 0) <= periods or min(horizon, replications) < 1):
        raise ValueError("Invalid landscape, crowd or visibility parameters.")

    exchanges = 0 if onset is None else (periods - onset) // interval
    states = rng.integers(1 << N, size=m, dtype=np.uint64)
    dimensions = np.broadcast_to(np.arange(N, dtype=np.int32), (m, N))
    domains = rng.permuted(dimensions, axis=1)[:, :breadth].copy()
    choices = rng.integers(breadth, size=(periods, m), dtype=np.int32)
    visible = rng.choice(m, visible_num, replace=False).astype(np.int32)
    orders = np.broadcast_to(visible, (exchanges, 1 if soft else m, visible_num)).copy()
    if exchanges:
        rng.permuted(orders, axis=2, out=orders)

    # At most one adoption per receiver per exchange. Keep all events until
    # the crowd's final adoption count is known, then sample without replacement.
    events = np.empty((m * exchanges, 2), dtype=np.uint64)
    counts = np.empty(exchanges, dtype=np.int32)
    fitness = np.empty(m * exchanges + 1)
    if lib.search(N, m, breadth, periods, onset or 0, interval, visible_num, soft,
                  masks, keys, domains, choices, orders, states, events, counts, fitness):
        raise RuntimeError("Crowd search failed.")
    adopted = int(counts[-1]) if exchanges else 0
    sample_size = (adopted * percent + 99) // 100
    potential = np.nan
    if sample_size:
        samples = events[measurement.choice(adopted, sample_size, replace=False)]
        draws = measurement.integers(breadth, size=(sample_size, replications, horizon),
                                     dtype=np.int32)
        potential = lib.potential(N, breadth, sample_size, replications, horizon,
                                  masks, keys, domains, samples, draws)

    ones = ((states[:, None] >> np.arange(N, dtype=np.uint64)) & 1).sum(axis=0)
    distance = 2 * int(np.sum(ones * (m - ones))) / (N * m * (m - 1))
    cumulative = np.cumsum(fitness[:adopted])
    trajectory = [float(cumulative[c - 1] / c) if c else np.nan for c in counts]
    return {
        "breakthrough_fitness": float(fitness[adopted]),
        "unique_solution_count": len(np.unique(states)),
        "pairwise_diversity": distance,
        "adopted_solution_fitness": trajectory[-1] if adopted else np.nan,
        "generative_potential": potential,
        "adoption_count": adopted,
        "generative_sample_size": sample_size,
        "exposure_count": exchanges,
        "first_exposure_period": onset + interval if exchanges else None,
        "adopted_solution_fitness_across_time": trajectory,
    }


def run_landscape(condition, seed, landscape_id, resets, threads=1):
    """One independent landscape, fresh crowds and separate measurement streams."""
    streams = np.random.SeedSequence([seed, landscape_id]).spawn(1 + 2 * resets)
    masks, keys = landscape(condition["N"], condition["K"], np.random.default_rng(streams[0]))
    results = [
        search_crowd(condition, masks, keys, np.random.default_rng(streams[1 + 2 * r]),
                     np.random.default_rng(streams[2 + 2 * r]))
        for r in range(resets)
    ]
    best = [row["breakthrough_fitness"] for row in results]
    low, high, ranks = exact_statistics(masks, keys, best, threads)
    span = high - low
    for row, rank in zip(results, ranks):
        row["breakthrough_rank"] = int(rank)
        row["global_peak_hit"] = int(rank == 1)
        for field in ("breakthrough_fitness", "adopted_solution_fitness"):
            row[field] = (row[field] - low) / span
        row["generative_potential"] /= span  # Gains are differences, so the offset cancels.
        series = row["adopted_solution_fitness_across_time"]
        row["adopted_solution_fitness_across_time"] = [(x - low) / span for x in series]
    return results
