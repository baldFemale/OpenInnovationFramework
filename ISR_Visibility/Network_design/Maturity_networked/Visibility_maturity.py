#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName: Visibility_maturity.py
# @Software : PyCharm
# Observing PEP 8 coding style

"""Maturity-based visibility in one networked crowd.

Run with the project's Crowd.py, Solver.py and Landscape.py in this directory.
Use "python Visibility_maturity.py --smoke-test" for a small, separate run.
The full experiment uses the original maturity grid and the networked defaults.
Results go in maturity_networked/ by default. The six original pickle names
remain compatible with Evaluator_maturity.ipynb. Each threshold also has a CSV
with one row per landscape and solver reset for each K.
"""

import argparse
import csv
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import List, NamedTuple

import numpy as np

from Crowd import Crowd
from Landscape import Landscape


# Minimum perceived fitness for disclosure, shared by the script and direct calls.
MATURITY_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.725,
                       0.75, 0.775, 0.8, 0.825, 0.85, 0.875, 0.9, 1.0)


class RunResult(NamedTuple):
    """The extent runner's eight outcomes plus adoption and disclosure counts."""

    breakthrough_fitness: float
    breakthrough_rank: int
    unique_solution_count: int
    pairwise_diversity: float
    adopted_solution_fitness: float
    adopted_solution_fitness_across_time: List[float]
    generative_potential: float
    global_peak_discovery: bool
    adoption_count: int
    visible_counts: List[int]


def exchange_visible_solutions(crowd, maturity_threshold, exposure_rng=None,
                               uniform_sharing_prob=1.0, sharing_rng=None):
    """Screen mature solutions in a fresh random order and return the number disclosed."""
    if exposure_rng is None:
        exposure_rng = np.random
    if sharing_rng is None:
        sharing_rng = exposure_rng

    # Freeze the visible states before any solver adopts at this event.
    visible_snapshot = []
    for index, agent in enumerate(crowd.agents):
        # Draw before checking maturity to match willingness across thresholds.
        if uniform_sharing_prob < 1.0 and sharing_rng.random() >= uniform_sharing_prob:
            continue
        if agent.visibility_status and agent.cog_fitness >= maturity_threshold:
            visible_snapshot.append((index, agent.state.copy()))
    if not visible_snapshot:
        return 0

    for agent_index, agent in enumerate(crowd.agents):
        for pool_index in exposure_rng.permutation(len(visible_snapshot)):
            contributor_index, solution = visible_snapshot[pool_index]
            if contributor_index == agent_index:
                continue
            if agent.search(solution=solution):
                crowd.adopted_solution_fitness_history.append(agent.fitness)
                if crowd.generative_sample_size:
                    # Uniform reservoir sampling over all crowd adoption events.
                    count = len(crowd.adopted_solution_fitness_history)
                    if len(crowd.generative_samples) < crowd.generative_sample_size:
                        crowd.generative_samples.append((agent, agent.state.copy()))
                    else:
                        sample_index = crowd.generative_rng.integers(count)
                        if sample_index < crowd.generative_sample_size:
                            crowd.generative_samples[sample_index] = (agent, agent.state.copy())
                break
    return len(visible_snapshot)


# mp version
def func(N=None, K=None, agent_num=None, knowledge_breadth=None, search_iteration=None,
         uniform_sharing_prob=1.0, maturity_threshold=None, visibility_interval=10,
         solver_reset_num=1, loop=None, return_dict=None, sema=None,
         generative_horizon=30, generative_replications=30,
         generative_sample_size=5, generative_seed=20261119,
         experiment_seed=20261120, *, landscape=None):
    """
    Maturity-based visibility experiment with a single population of solvers.

    After local search at each visibility interval, a solver can disclose its
    complete solution if its perceived fitness reaches maturity_threshold.
    The main experiment fixes uniform_sharing_prob at 1.0.

    All solvers screen the same snapshot in independently randomized orders.
    Each skips its own solution and adopts the first strict improvement in
    perceived fitness. An adoption can enter the next snapshot.

    Each landscape has solver_reset_num fresh crowds. The eight primary outcomes
    cover the whole crowd. Direct calls also return adoption and disclosure counts.
    """
    try:
        if visibility_interval is None:
            visibility_interval = 10
        _validate_design(N, (K,), knowledge_breadth, (maturity_threshold,), uniform_sharing_prob)
        _integer("visibility_interval", visibility_interval)
        _integer("search_iteration", search_iteration)
        _integer("solver_reset_num", solver_reset_num)
        _integer("agent_num", agent_num)
        _integer("generative_replications", generative_replications)
        _integer("generative_horizon", generative_horizon, minimum=0)
        _integer("generative_sample_size", generative_sample_size, minimum=0)

        # Reuse the same landscape across solver resets and maturity thresholds.
        repetition = loop if loop is not None else 0
        if landscape is None:
            landscape = _new_landscape(N, K, repetition, experiment_seed)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            # Match initial crowds across thresholds and keep measurement independent.
            seed_parts = [experiment_seed, N, K, repetition, solver_reset]
            _seed_search(seed_parts + [2])
            exposure_rng = np.random.default_rng(seed_parts + [3])
            sharing_rng = np.random.default_rng(seed_parts + [4])
            generative_rng = np.random.default_rng(
                [generative_seed, K, repetition, solver_reset]
            )
            crowd = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                          landscape=landscape, generative_sample_size=generative_sample_size,
                          generative_rng=generative_rng)

            # Every solver is eligible. Maturity is checked at each exchange.
            crowd.set_visibility_status(visibility_extent=1.0)

            history = crowd.adopted_solution_fitness_history
            adopted_solution_fitness_across_time = []
            visible_counts = []

            for period in range(search_iteration):
                # All solvers search locally before any scheduled exchange.
                crowd.search()

                if (period + 1) % visibility_interval == 0:
                    visible_count = exchange_visible_solutions(
                        crowd, maturity_threshold, exposure_rng, uniform_sharing_prob, sharing_rng
                    )
                    visible_counts.append(visible_count)

                    # Record cumulative mean objective fitness at each exchange.
                    adopted_solution_fitness_across_time.append(
                        float(np.mean(history)) if history else np.nan
                    )

            # DVs are measured on the entire crowd after the last search period.
            fitness_list = [agent.fitness for agent in crowd.agents]
            fitness_rank_list = [
                landscape.query_fitness_rank(state=agent.state)
                for agent in crowd.agents
            ]

            breakthrough_fitness = max(fitness_list)
            breakthrough_rank = min(fitness_rank_list)
            global_peak_discovery = breakthrough_rank == 1

            unique_solution_count = crowd.unique_solution_count()
            pairwise_diversity = crowd.calculate_pairwise_solution_distance()

            adopted_solution_fitness = (
                adopted_solution_fitness_across_time[-1]
                if adopted_solution_fitness_across_time else np.nan
            )

            # Post-run continuations leave the observed search paths unchanged.
            generative_potential = crowd.calculate_generative_potential(
                horizon=generative_horizon, replications=generative_replications
            )
            adoption_count = len(history)

            solver_reset_returns.append(RunResult(
                breakthrough_fitness,
                breakthrough_rank,
                unique_solution_count,
                pairwise_diversity,
                adopted_solution_fitness,
                adopted_solution_fitness_across_time,
                generative_potential,
                global_peak_discovery,
                adoption_count,
                visible_counts,
            ))

        # Keep the same eight columns as the primary experiments in return_dict.
        if return_dict is not None:
            return_dict[loop] = [list(run[:8]) for run in solver_reset_returns]
        return solver_reset_returns
    finally:
        if sema is not None:
            sema.release()


def _seed_search(parts):
    """Landscape and Solver use NumPy's global RNG, as in the onset runner."""
    np.random.seed(int(np.random.SeedSequence(parts).generate_state(1)[0]))


def _new_landscape(N, K, loop, experiment_seed):
    _seed_search([experiment_seed, N, K, loop])
    return Landscape(N=N, K=K)


def _integer(name, value, minimum=1):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _validate_design(N, K_list, knowledge_breadth, thresholds, uniform_sharing_prob):
    _integer("N", N)
    _integer("knowledge_breadth", knowledge_breadth)
    if knowledge_breadth > N:
        raise ValueError("knowledge_breadth cannot exceed N.")
    if not K_list or len(set(K_list)) != len(K_list):
        raise ValueError("Supply a nonempty list of distinct K values.")
    for K in K_list:
        _integer("K", K, minimum=0)
        if K >= N:
            raise ValueError("K must be smaller than N.")
    if not thresholds or len(set(thresholds)) != len(thresholds):
        raise ValueError("Supply a nonempty grid of distinct maturity thresholds.")
    if any(t is None or not 0 <= t <= 1 for t in thresholds):
        raise ValueError("maturity_threshold must be between 0 and 1.")
    if uniform_sharing_prob is None or not 0 <= uniform_sharing_prob <= 1:
        raise ValueError("uniform_sharing_prob must be between 0 and 1.")


def _run_landscape(loop, *, K, thresholds, settings):
    """Run all maturity thresholds on the same landscape for this repetition."""
    landscape = _new_landscape(settings["N"], K, loop, settings["experiment_seed"])
    results = {}
    for maturity_threshold in thresholds:
        results[maturity_threshold] = func(
            K=K, loop=loop, maturity_threshold=maturity_threshold, landscape=landscape, **settings
        )
    return results


def _mean_defined(values):
    """Equal-weight means by run, preserving undefined events without warnings."""
    data = np.asarray(values, dtype=float)
    count = np.sum(~np.isnan(data), axis=0)
    return np.divide(
        np.nansum(data, axis=0), count, out=np.full(data.shape[1:], np.nan), where=count > 0
    ).tolist()


def _summarize(landscapes, agent_num):
    # Average over all runs, retaining the landscape and reset indices for peak hits.
    runs = [run for solver_reset_returns in landscapes for run in solver_reset_returns]
    global_peak_discovery_by_run = np.array([
        [run.global_peak_discovery for run in solver_reset_returns]
        for solver_reset_returns in landscapes
    ], dtype=bool)

    return {
        "breakthrough_fitness": float(np.mean([run.breakthrough_fitness for run in runs])),
        "breakthrough_rank": float(np.mean([run.breakthrough_rank for run in runs])),
        "global_peak_probability": float(global_peak_discovery_by_run.mean()),
        "global_peak_discovery": global_peak_discovery_by_run,
        "global_peak_hits_by_run": global_peak_discovery_by_run,
        "unique_solution_count": float(np.mean([run.unique_solution_count for run in runs])),
        "pairwise_diversity": float(np.mean([run.pairwise_diversity for run in runs])),
        "adopted_solution_fitness": _mean_defined([run.adopted_solution_fitness for run in runs]),
        "adopted_solution_fitness_across_time": _mean_defined(
            [run.adopted_solution_fitness_across_time for run in runs]
        ),
        "generative_potential": _mean_defined([run.generative_potential for run in runs]),
        "realized_visibility_extent_across_time": (
            np.mean([run.visible_counts for run in runs], axis=0) / agent_num
        ).tolist(),
    }


def _write_runs(path, K, threshold, landscapes, settings, first_K):
    """Retain landscape and reset IDs for paired comparisons across thresholds."""
    with path.open("w" if first_K else "a", newline="") as out_file:
        writer = csv.writer(out_file)
        if first_K:
            writer.writerow([
                "maturity_threshold", "K", "landscape_replication", "solver_reset",
                *settings, "breakthrough_fitness", "breakthrough_rank", "unique_solution_count",
                "pairwise_diversity", "adopted_solution_fitness", "generative_potential",
                "global_peak_hit", "adoption_count", "disclosure_count",
                "realized_visibility_extent",
            ])
        for loop, solver_reset_returns in enumerate(landscapes):
            for solver_reset, run in enumerate(solver_reset_returns):
                opportunities = len(run.visible_counts) * settings["agent_num"]
                disclosures = sum(run.visible_counts)
                writer.writerow([
                    threshold, K, loop, solver_reset, *settings.values(), *run[:5],
                    run.generative_potential, int(run.global_peak_discovery), run.adoption_count,
                    disclosures, disclosures / opportunities if opportunities else np.nan,
                ])


def run_experiment(output_dir="maturity_networked", concurrency=1, *,
                   maturity_threshold_list=MATURITY_THRESHOLDS, K_list=None,
                   landscape_iteration=300, solver_reset_num=5, search_iteration=300,
                   N=18, knowledge_breadth=9, agent_num=100, visibility_interval=10,
                   uniform_sharing_prob=1.0, experiment_seed=20261120,
                   generative_horizon=30, generative_replications=30,
                   generative_sample_size=5, generative_seed=20261119):
    """Run the threshold sweep and save outcomes in the specified K order."""
    _integer("concurrency", concurrency)
    _integer("landscape_iteration", landscape_iteration)
    _integer("N", N)
    K_list = tuple(range(N // 2, N) if K_list is None else K_list)
    maturity_threshold_list = tuple(maturity_threshold_list)
    _validate_design(N, K_list, knowledge_breadth, maturity_threshold_list, uniform_sharing_prob)
    if visibility_interval is None:
        visibility_interval = 10

    # This order also determines the parameter columns in the run-level CSV.
    settings = {
        "N": N,
        "agent_num": agent_num,
        "knowledge_breadth": knowledge_breadth,
        "search_iteration": search_iteration,
        "visibility_interval": visibility_interval,
        "uniform_sharing_prob": uniform_sharing_prob,
        "solver_reset_num": solver_reset_num,
        "experiment_seed": experiment_seed,
        "generative_seed": generative_seed,
        "generative_horizon": generative_horizon,
        "generative_replications": generative_replications,
        "generative_sample_size": generative_sample_size,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Group DVs by threshold. Each worker builds one landscape for all thresholds.
    results_across_K = {threshold: {} for threshold in maturity_threshold_list}
    for K_index, K in enumerate(K_list):
        worker = partial(_run_landscape, K=K, thresholds=maturity_threshold_list, settings=settings)
        if concurrency == 1:
            landscape_returns = list(map(worker, range(landscape_iteration)))
        else:
            with ProcessPoolExecutor(max_workers=min(concurrency, landscape_iteration)) as pool:
                landscape_returns = list(pool.map(worker, range(landscape_iteration)))

        for maturity_threshold in maturity_threshold_list:
            landscapes = [result[maturity_threshold] for result in landscape_returns]
            if any(len(resets) != solver_reset_num for resets in landscapes):
                raise RuntimeError(f"Missing solver resets for K={K}, threshold={maturity_threshold}.")

            for measure, value in _summarize(landscapes, agent_num).items():
                results_across_K[maturity_threshold].setdefault(measure, []).append(value)

            filename = (f"maturity_threshold_{maturity_threshold}_interval_{visibility_interval}_"
                        f"size_{agent_num}_networked_runs.csv")
            _write_runs(output_dir / filename, K, maturity_threshold, landscapes, settings, K_index == 0)
        print(f"Finished K={K} for {len(maturity_threshold_list)} thresholds.", flush=True)

    # Save whole-crowd results across K using the maturity evaluator's filenames.
    for maturity_threshold, measures in results_across_K.items():
        for measure, values in measures.items():
            filename = f"maturity_threshold_{maturity_threshold}_{measure}_across_K_size_{agent_num}"
            with (output_dir / filename).open("wb") as out_file:
                pickle.dump(values, out_file)
    return output_dir


def _parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Run a small separate test grid.")
    parser.add_argument("--output-dir", type=Path, default=Path("maturity_networked"),
                        help="Result folder. Smoke tests use a separate smoke_test subfolder.")

    # Limit local concurrency because high-K landscapes are memory intensive.
    local_workers = min(4, os.cpu_count() or 1)
    default_workers = min(100, int(os.environ.get("SLURM_CPUS_PER_TASK", local_workers)))
    parser.add_argument("--workers", type=int, default=default_workers,
                        help="Parallel landscapes. Defaults to up to 4 locally or 100 on Slurm.")
    return parser.parse_args()


if __name__ == '__main__':
    args = _parse_arguments()
    t0 = time.monotonic()

    landscape_iteration = 300
    solver_reset_num = 5  # Fresh crowds per landscape.
    search_iteration = 300

    # Generative potential after adoption.
    generative_horizon = 30
    generative_replications = 30  # Independent continuations per sampled adoption.
    generative_sample_size = 5  # Uniformly sampled adoptions per run.
    generative_seed = 20261119  # Independent of the original search.

    # Binary NK landscapes in the upper half of the complexity range.
    N = 18
    K_list = list(range(N // 2, N))  # K = 9, 10, ..., 17.
    knowledge_breadth = 9  # Each solver knows half the dimensions.

    # Vary the minimum perceived fitness for disclosure, holding willingness fixed.
    maturity_threshold_list = MATURITY_THRESHOLDS
    uniform_sharing_prob = 1.0
    visibility_interval = 10  # Local search periods between exchanges.

    agent_num = 100
    experiment_seed = 20261120  # Match landscapes and initial crowds across thresholds.
    concurrency = args.workers
    output_dir = args.output_dir

    # Keep the small test grid separate from the full experiment.
    if args.smoke_test:
        landscape_iteration = 2
        solver_reset_num = 2
        search_iteration = 30
        generative_horizon = 4
        generative_replications = 3
        generative_sample_size = 2
        N = 6
        K_list = [3, 5]
        knowledge_breadth = 3
        maturity_threshold_list = [0.0, 0.7, 1.0]
        agent_num = 10
        output_dir = output_dir / "smoke_test"

    folder = run_experiment(
        output_dir=output_dir, concurrency=concurrency,
        landscape_iteration=landscape_iteration, solver_reset_num=solver_reset_num,
        search_iteration=search_iteration, N=N, K_list=K_list,
        knowledge_breadth=knowledge_breadth, agent_num=agent_num,
        maturity_threshold_list=maturity_threshold_list, uniform_sharing_prob=uniform_sharing_prob,
        visibility_interval=visibility_interval, experiment_seed=experiment_seed,
        generative_horizon=generative_horizon, generative_replications=generative_replications,
        generative_sample_size=generative_sample_size, generative_seed=generative_seed,
    )

    t1 = time.monotonic()
    print(f"Networked maturity complete in {t1 - t0:.1f}s. Results in {folder.resolve()}")
