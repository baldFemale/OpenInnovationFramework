#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Author   : Junyi
"""Generate run-level regression data for networked visibility experiments."""

import csv
import datetime
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from Crowd import Crowd
from Landscape import Landscape


def set_ranked_visibility(crowd, visible_num):
    """Choose the current top contributors immediately before an exchange."""
    if 0 < visible_num < len(crowd.agents):
        candidates = np.random.permutation(len(crowd.agents)).tolist()
        # Equally fit solvers retain their random order at the cutoff.
        candidates.sort(key=lambda index: crowd.agents[index].fitness, reverse=True)
        visible_indices = set(candidates[:visible_num])
    else:
        visible_indices = range(visible_num)

    for index, agent in enumerate(crowd.agents):
        agent.visibility_status = index in visible_indices


def exchange_visible_solutions(crowd, selection_rule):
    """Use the same pre-adoption snapshot for every solver in this exchange."""
    snapshot = [
        (index, agent.fitness, agent.state.copy())
        for index, agent in enumerate(crowd.agents) if agent.visibility_status
    ]
    if not snapshot:
        return

    pool_size = len(snapshot)
    if selection_rule == "soft":
        # All solvers see the same descending fitness order. The initial shuffle
        # determines how equally fit solutions are ordered within this event.
        np.random.shuffle(snapshot)
        snapshot.sort(key=lambda entry: entry[1], reverse=True)

    for agent_index, agent in enumerate(crowd.agents):
        if selection_rule == "soft":
            order = range(pool_size)
        else:
            order = np.random.permutation(pool_size)
        for pool_index in order:
            contributor_index, _, solution = snapshot[pool_index]
            if contributor_index == agent_index:
                continue
            if agent.search(solution=solution):
                crowd.adopted_solution_fitness_history.append(agent.fitness)
                # Sample adoption events uniformly for the generative measure.
                if crowd.generative_sample_size:
                    count = len(crowd.adopted_solution_fitness_history)
                    event = (agent, agent.state.copy())
                    if len(crowd.generative_samples) < crowd.generative_sample_size:
                        crowd.generative_samples.append(event)
                    else:
                        sample_index = crowd.generative_rng.integers(count)
                        if sample_index < crowd.generative_sample_size:
                            crowd.generative_samples[sample_index] = event
                break


def func(N, K, agent_num, knowledge_breadth, search_iteration, visibility_extent,
         visibility_start=0, visibility_interval=10, solver_reset_num=1, loop=0,
         selection_rule="random", generative_horizon=30, generative_replications=30,
         generative_sample_size=5, generative_seed=20261119):
    """Run independent crowds on one landscape for one experimental condition.

    Random and soft selection fix a random subset of contributors per crowd.
    Hard selection refreshes contributors by objective fitness at each event.
    All solvers search locally, can learn from peers, and enter the outcomes.
    Periods are numbered from 1. First exposure is onset + interval.
    """
    for value in (search_iteration, visibility_interval, solver_reset_num):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("Search periods, exposure interval and resets must be positive integers.")
    if not 0 <= visibility_extent <= 1:
        raise ValueError("visibility_extent must be in [0, 1].")
    if visibility_extent == 0:
        if visibility_start is not None or selection_rule is not None:
            raise ValueError("Zero extent requires visibility_start=None and selection_rule=None.")
    else:
        if selection_rule not in ("random", "soft", "hard"):
            raise ValueError("selection_rule must be random, soft or hard.")
        if (not isinstance(visibility_start, (int, np.integer))
                or not 0 <= visibility_start <= search_iteration):
            raise ValueError("Onset must be an integer from zero to the number of search periods.")

    np.random.seed(None)
    landscape = Landscape(N=N, K=K)
    visible_num = int(round(visibility_extent * agent_num))
    results = []
    for solver_reset in range(solver_reset_num):
        generative_rng = np.random.default_rng([generative_seed, K, loop, solver_reset])
        crowd = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                      landscape=landscape, generative_sample_size=generative_sample_size,
                      generative_rng=generative_rng)
        if selection_rule != "hard":
            crowd.set_visibility_status(visibility_extent=visibility_extent)

        trajectory = []
        for period in range(1, search_iteration + 1):
            crowd.search()
            if visibility_start is None or period <= visibility_start:
                continue
            if (period - visibility_start) % visibility_interval != 0:
                continue
            if selection_rule == "hard":
                set_ranked_visibility(crowd, visible_num)
            exchange_visible_solutions(crowd, selection_rule)
            history = crowd.adopted_solution_fitness_history
            trajectory.append(float(np.mean(history)) if history else np.nan)

        best_rank = min(landscape.query_fitness_rank(state=agent.state) for agent in crowd.agents)
        history = crowd.adopted_solution_fitness_history
        results.append({
            "breakthrough_fitness": max(agent.fitness for agent in crowd.agents),
            "breakthrough_rank": best_rank,
            "global_peak_hit": int(best_rank == 1),
            "unique_solution_count": crowd.unique_solution_count(),
            "pairwise_diversity": crowd.calculate_pairwise_solution_distance(),
            "adopted_solution_fitness": float(np.mean(history)) if history else np.nan,
            "generative_potential": crowd.calculate_generative_potential(
                horizon=generative_horizon, replications=generative_replications
            ),
            "adoption_count": len(history),
            "exposure_count": len(trajectory),
            "first_exposure_period": visibility_start + visibility_interval if trajectory else None,
            "adopted_solution_fitness_across_time": trajectory,
        })
    return results


if __name__ == "__main__":
    # Regression budget per condition and K. Five independent crowds share each landscape.
    landscape_iteration = 200
    solver_reset_num = 5
    search_iteration = 300
    N = 18
    K_list = list(range(9, N))
    knowledge_breadth = 11
    agent_num = 100
    concurrency = 100

    visibility_interval = 10
    visibility_extent_list = [0.0, 0.03, 0.06, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    visibility_start_list = [0, 10, 20, 40, 80, 100, 200, 250, 260, 270, 280, 290]
    selection_rules = ["random", "soft", "hard"]

    generative_horizon = 30
    generative_replications = 30
    generative_sample_size = 5
    generative_seed = 20261119

    # At zero visibility there is a single searching-apart condition per K.
    conditions = []
    for extent in visibility_extent_list:
        if extent == 0:
            conditions.append((extent, None, None))
        else:
            conditions.extend((extent, onset, rule)
                              for onset in visibility_start_list for rule in selection_rules)

    now = datetime.datetime.now()
    output_dir = Path(__file__).resolve().parent / (
        "visibility_extent_onset_selection_results_" + now.strftime("%Y%m%d_%H%M%S_%f")
    )
    trajectory_dir = output_dir / "adoption_trajectories"
    trajectory_dir.mkdir(parents=True)
    csv_path = output_dir / "visibility_extent_onset_selection_runs.csv"
    fieldnames = [
        "Extent", "Onset", "SelectionRule", "SoftSelection", "HardSelection",
        "K", "landscape_id", "landscape_repetition", "solver_reset",
        "breakthrough_fitness", "breakthrough_rank", "global_peak_hit",
        "unique_solution_count", "pairwise_diversity", "adopted_solution_fitness",
        "generative_potential", "adoption_count", "exposure_count", "first_exposure_period",
    ]

    landscape_id = 0
    row_count = 0
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for extent, onset, rule in conditions:
            for K in K_list:
                # Landscapes are drawn independently for every condition and K.
                with ProcessPoolExecutor(max_workers=min(concurrency, landscape_iteration)) as pool:
                    jobs = [
                        pool.submit(func, N, K, agent_num, knowledge_breadth, search_iteration,
                                    extent, onset, visibility_interval, solver_reset_num, loop,
                                    selection_rule=rule, generative_horizon=generative_horizon,
                                    generative_replications=generative_replications,
                                    generative_sample_size=generative_sample_size,
                                    generative_seed=generative_seed)
                        for loop in range(landscape_iteration)
                    ]
                    landscape_returns = [job.result() for job in jobs]

                condition = {
                    "Extent": extent, "Onset": onset, "SelectionRule": rule or "none",
                    "SoftSelection": int(rule == "soft"), "HardSelection": int(rule == "hard"),
                    "K": K,
                }
                trajectories = []
                for repetition, results in enumerate(landscape_returns):
                    if len(results) != solver_reset_num:
                        raise RuntimeError(f"Missing solver resets for landscape {landscape_id}.")
                    for reset, result in enumerate(results):
                        run_id = {"landscape_id": landscape_id,
                                  "landscape_repetition": repetition, "solver_reset": reset}
                        trajectory = result.pop("adopted_solution_fitness_across_time")
                        writer.writerow({**condition, **run_id, **result})
                        trajectories.append({**run_id, "adopted_solution_fitness_across_time": trajectory})
                        row_count += 1
                    landscape_id += 1

                trajectory_path = trajectory_dir / f"extent_{extent:.2f}_onset_{onset}_selection_{rule}_K_{K}.pkl"
                with trajectory_path.open("wb") as out_file:
                    pickle.dump({**condition, "visibility_interval": visibility_interval,
                                 "trajectories": trajectories}, out_file, protocol=pickle.HIGHEST_PROTOCOL)
                csv_file.flush()
                print(f"Saved extent={extent}, onset={onset}, rule={rule}, K={K}", flush=True)

    expected = len(conditions) * len(K_list) * landscape_iteration * solver_reset_num
    if row_count != expected:
        raise RuntimeError(f"Expected {expected} observations, saved {row_count}.")
    print(f"Saved {row_count:,} observations to {csv_path}")
    print(f"Adoption trajectories: {trajectory_dir}")
