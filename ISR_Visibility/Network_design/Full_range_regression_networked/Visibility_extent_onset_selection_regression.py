#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Author   : Junyi
"""Cross visibility extent, onset and prioritization for the main regression.

Extent fixes the share of randomly chosen contributors. Onset determines
when exchanges begin. Prioritization determines the order in which solvers
screen the visible solutions. Each row represents one crowd on one landscape.
"""

import csv
import datetime
import multiprocessing as mp
import os
import pickle
import time
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np

from Crowd import Crowd
from Landscape import Landscape


PRIORITIZATION_RULES = ("random", "soft")


def exchange_visible_solutions(crowd, selection_rule):
    """Use the same pre-adoption snapshot for every solver in this exchange."""
    if selection_rule not in PRIORITIZATION_RULES:
        raise ValueError("selection_rule must be 'random' or 'soft'.")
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

    Each crowd keeps a fixed, randomly assigned set of contributors.
    Random order is drawn independently for each solver at each exchange.
    Soft prioritization gives all solvers one ranking by objective fitness.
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
        if selection_rule not in PRIORITIZATION_RULES:
            raise ValueError("selection_rule must be 'random' or 'soft'.")
        if (not isinstance(visibility_start, (int, np.integer))
                or not 0 <= visibility_start <= search_iteration):
            raise ValueError("Onset must be an integer from zero to the number of search periods.")

    np.random.seed(None)
    landscape = Landscape(N=N, K=K)
    results = []
    for solver_reset in range(solver_reset_num):
        generative_rng = np.random.default_rng([generative_seed, K, loop, solver_reset])
        crowd = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                      landscape=landscape, generative_sample_size=generative_sample_size,
                      generative_rng=generative_rng)
        crowd.set_visibility_status(visibility_extent=visibility_extent)

        trajectory = []
        for period in range(1, search_iteration + 1):
            crowd.search()
            if visibility_start is None or period <= visibility_start:
                continue
            if (period - visibility_start) % visibility_interval != 0:
                continue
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


def _run_landscape(sender, repetition, parameters):
    """Return one landscape's crowd results, then exit the worker."""
    with sender:
        sender.send(func(loop=repetition, **parameters))


def run_configuration(landscape_iteration, concurrency, label, **parameters):
    """Keep at most concurrency workers alive and collect results in repetition order."""
    if min(landscape_iteration, concurrency) < 1:
        raise ValueError("Landscape count and concurrency must be positive.")
    results = [None] * landscape_iteration
    active = {}
    started = completed = 0
    try:
        while completed < landscape_iteration:
            while started < landscape_iteration and len(active) < concurrency:
                receiver, sender = mp.Pipe(duplex=False)
                worker = mp.Process(target=_run_landscape, args=(sender, started, parameters))
                try:
                    worker.start()
                except BaseException:
                    receiver.close()
                    raise
                finally:
                    # A failed child must produce EOF rather than leave the parent waiting.
                    sender.close()
                active[receiver] = (started, worker)
                started += 1

            # Drain each pipe before joining so a large trajectory cannot block the child.
            for receiver in wait(active):
                repetition, worker = active[receiver]
                try:
                    result = receiver.recv()
                except EOFError:
                    result = None
                worker.join()
                exitcode = worker.exitcode
                receiver.close()
                worker.close()
                del active[receiver]
                if exitcode != 0 or result is None:
                    raise RuntimeError(f"{label} landscape {repetition} failed (exit code {exitcode}).")
                if len(result) != parameters["solver_reset_num"]:
                    raise RuntimeError(f"{label} missing crowd results for landscape {repetition}.")
                results[repetition] = result
                completed += 1
                if completed < landscape_iteration and completed % concurrency == 0:
                    print(f"RUNNING {label} | {completed}/{landscape_iteration} landscapes finished",
                          flush=True)
    finally:
        # Also reap the remaining workers on an exception or keyboard interrupt.
        for _, worker in active.values():
            if worker.is_alive():
                worker.terminate()
        for receiver, (_, worker) in active.items():
            receiver.close()
            worker.join()
            worker.close()
    return results


def _sync_file(file):
    file.flush()
    os.fsync(file.fileno())


if __name__ == "__main__":
    # Match the three experiments. Five fresh crowds share each landscape.
    landscape_iteration = 100
    solver_reset_num = 5
    search_iteration = 300
    N = 18
    K_list = list(range(9, N))
    knowledge_breadth = 9
    agent_num = 100
    concurrency = 100

    visibility_interval = 10
    visibility_extent_list = [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    visibility_start_list = [0, 10, 20, 40, 80, 100, 200, 250, 260, 270, 280, 290]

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
                              for onset in visibility_start_list for rule in PRIORITIZATION_RULES)

    now = datetime.datetime.now()
    output_dir = Path(__file__).resolve().parent / (
        "visibility_extent_onset_selection_results_" + now.strftime("%Y%m%d_%H%M%S_%f")
    )
    trajectory_dir = output_dir / "adoption_trajectories"
    trajectory_dir.mkdir(parents=True)
    csv_path = output_dir / "visibility_extent_onset_selection_runs.csv"
    fieldnames = [
        "Extent", "Onset", "SelectionRule", "PerformanceSelection",
        "K", "landscape_id", "landscape_repetition", "solver_reset",
        "N", "knowledge_breadth", "agent_num", "search_iteration", "visibility_interval",
        "breakthrough_fitness", "breakthrough_rank", "global_peak_hit",
        "unique_solution_count", "pairwise_diversity", "adopted_solution_fitness",
        "generative_potential", "adoption_count", "exposure_count", "first_exposure_period",
    ]

    total = len(conditions) * len(K_list)
    rows_per_config = landscape_iteration * solver_reset_num
    expected = total * rows_per_config
    start_time = time.monotonic()
    print(f"Starting {total:,} configurations | {rows_per_config:,} rows each | "
          f"{expected:,} rows total | up to {concurrency} workers", flush=True)
    print(f"Regression CSV: {csv_path}\nAdoption trajectories: {trajectory_dir}", flush=True)
    with csv_path.open("x", newline="", encoding="utf-8") as csv_file:
        csv.DictWriter(csv_file, fieldnames=fieldnames).writeheader()

    landscape_id = 0
    row_count = 0
    config_index = 0
    for extent, onset, rule in conditions:
        for K in K_list:
            config_index += 1
            label = (f"[{config_index:,}/{total:,}] extent={extent:.2f} onset={onset} "
                     f"rule={rule or 'none'} K={K}")
            config_start = time.monotonic()
            print(f"START {label}", flush=True)
            # Draw landscapes independently for each configuration. All workers
            # have exited and been joined before we write this configuration.
            landscape_returns = run_configuration(
                landscape_iteration, concurrency, label,
                N=N, K=K, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                search_iteration=search_iteration, visibility_extent=extent,
                visibility_start=onset, visibility_interval=visibility_interval,
                solver_reset_num=solver_reset_num, selection_rule=rule,
                generative_horizon=generative_horizon, generative_replications=generative_replications,
                generative_sample_size=generative_sample_size, generative_seed=generative_seed,
            )

            # The regression uses the legacy name PerformanceSelection for
            # prioritization. Both onset and priority are undefined at zero extent.
            condition = {
                "Extent": extent, "Onset": onset, "SelectionRule": rule or "none",
                "PerformanceSelection": None if rule is None else int(rule == "soft"),
                "K": K, "N": N, "knowledge_breadth": knowledge_breadth,
                "agent_num": agent_num, "search_iteration": search_iteration,
                "visibility_interval": visibility_interval,
            }
            rows = []
            trajectories = []
            for repetition, results in enumerate(landscape_returns):
                for reset, result in enumerate(results):
                    run_id = {"landscape_id": landscape_id,
                              "landscape_repetition": repetition, "solver_reset": reset}
                    trajectory = result.pop("adopted_solution_fitness_across_time")
                    rows.append({**condition, **run_id, **result})
                    trajectories.append({**run_id, "adopted_solution_fitness_across_time": trajectory})
                landscape_id += 1

            # Publish the final trajectory filename only after both files are synced.
            trajectory_path = trajectory_dir / f"extent_{extent:.2f}_onset_{onset}_selection_{rule}_K_{K}.pkl"
            pending_path = trajectory_path.with_suffix(".pkl.tmp")
            with pending_path.open("wb") as out_file:
                pickle.dump({**condition, "trajectories": trajectories},
                            out_file, protocol=pickle.HIGHEST_PROTOCOL)
                _sync_file(out_file)
            with csv_path.open("a", newline="", encoding="utf-8") as csv_file:
                csv.DictWriter(csv_file, fieldnames=fieldnames).writerows(rows)
                _sync_file(csv_file)
            pending_path.replace(trajectory_path)

            row_count += len(rows)
            now_monotonic = time.monotonic()
            elapsed = datetime.timedelta(seconds=int(now_monotonic - start_time))
            print(f"SAVED {label} | {config_index / total:.2%} | +{len(rows):,} rows | "
                  f"{row_count:,}/{expected:,} rows saved | "
                  f"configuration {now_monotonic - config_start:.1f}s | elapsed {elapsed}", flush=True)

    if row_count != expected:
        raise RuntimeError(f"Expected {expected} observations, saved {row_count}.")
    print(f"Saved {row_count:,} observations to {csv_path}", flush=True)
    print(f"Adoption trajectories: {trajectory_dir}", flush=True)
