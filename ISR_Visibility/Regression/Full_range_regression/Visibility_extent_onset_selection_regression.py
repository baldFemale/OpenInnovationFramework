#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName : Visibility_extent_onset_selection_regression.py
# @Software : PyCharm
# Observing PEP 8 coding style

import argparse
import csv
import datetime
import multiprocessing as mp
import os
import pickle
import time
from itertools import product
from multiprocessing import Semaphore

import numpy as np
from Landscape import Landscape
from Crowd import Crowd


# mp version
def func(N=None, K=None, agent_num=None, knowledge_breadth=None, search_iteration=None,
         visibility_extent=None, visibility_start=0, visibility_interval=10, solver_reset_num=1,
         loop=None, return_dict=None, sema=None, performance_selection=0):
    """
    Full factorial visibility extent x onset x selection with separate sender and receiver crowds.

    visibility_extent determines the proportion of senders whose solutions
    are visible. Their identities are fixed throughout each solver reset.

    performance_selection = 0: random evaluation (unchanged sender pool order).
    performance_selection = 1: performance-based evaluation (best objective rank first).
    The visible set is identical in definition under both rules; only evaluation
    priority changes. Stable sorting preserves the original order for tied ranks.

    Visibility starts at visibility_start, then recurs every
    visibility_interval periods, following ordinary local search.
    visibility_start is a zero-based period index: an onset of 0 means
    visibility first follows the first search step.

    Both crowds search throughout. Receiver solutions never feed back into
    the sender pool. All outcomes are measured only on the receiver crowd.
    Adoption-quality trajectories contain one entry per visibility event.

    One landscape is generated for each landscape repetition. The
    solver_reset_num independent sender/receiver crowds share that landscape.
    Every solver reset's outcomes are returned separately (not averaged).
    """
    try:
        np.random.seed(None)

        if visibility_extent is None or not 0 <= visibility_extent <= 1:
            raise ValueError("visibility_extent must be in [0, 1].")

        if visibility_extent == 0:
            # Searching apart: onset and selection are not defined.
            if visibility_start is not None or performance_selection is not None:
                raise ValueError("Zero extent requires onset=None and selection=None.")
        else:
            if performance_selection not in (0, 1):
                raise ValueError("performance_selection must be 0 (random) or 1 (performance-based).")
            if visibility_start is None or not 0 <= visibility_start < search_iteration:
                raise ValueError("visibility_start must be a valid zero-based search period.")

        if visibility_interval is None:
            visibility_interval = 10
        visibility_interval = int(visibility_interval)
        if visibility_interval < 1:
            raise ValueError("visibility_interval must be a positive integer.")

        solver_reset_num = int(solver_reset_num)
        if solver_reset_num < 1:
            raise ValueError("solver_reset_num must be a positive integer.")

        # Generate one landscape; run independent crowds on the same landscape.
        landscape = Landscape(N=N, K=K)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            crowd_sender = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                                 landscape=landscape)
            crowd_receiver = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                                   landscape=landscape)
            if visibility_extent > 0:
                crowd_sender.set_visibility_status(visibility_extent=visibility_extent)

            # Search-process trajectory: cumulative mean true fitness of adopted solutions.
            adopted_solution_fitness_across_time = []

            for period in range(search_iteration):
                # Both crowds conduct their own independent search.
                crowd_sender.search()
                crowd_receiver.search()

                if (visibility_extent > 0 and period >= visibility_start
                        and (period - visibility_start) % visibility_interval == 0):
                    # Visible senders disclose their complete current solutions.
                    crowd_sender.get_visible_pool()

                    # Receiver solutions never feed back into the sender pool.
                    crowd_receiver.solution_pool = [
                        solution.copy() for solution in crowd_sender.solution_pool
                    ]
                    if performance_selection == 1:
                        # Same soft-selection rule as Visibility_rank_selection.py.
                        # Keep all visible solutions; lower NK rank means better fitness.
                        crowd_receiver.solution_pool.sort(
                            key=lambda solution: landscape.query_fitness_rank(state=solution)
                        )

                    crowd_receiver.learn_from_visible_pool()

                    adopted_solution_fitness_across_time.append(
                        np.mean(crowd_receiver.adopted_solution_fitness_history)
                        if crowd_receiver.adopted_solution_fitness_history else np.nan
                    )

            # All dependent variables are measured on the receiver crowd.
            performance_list = [agent.fitness for agent in crowd_receiver.agents]
            fitness_rank_list = [
                landscape.query_fitness_rank(state=agent.state)
                for agent in crowd_receiver.agents
            ]

            breakthrough_fitness = max(performance_list)
            breakthrough_rank = min(fitness_rank_list)  # Smaller rank is better; rank 1 is global best.

            # Number of unique complete solutions among receivers.
            full_solution_set = set()
            for agent in crowd_receiver.agents:
                solution_str = "".join([str(bit) for bit in agent.state])
                full_solution_set.add(solution_str)
            unique_solution_count = len(full_solution_set)

            # Average pairwise normalized Hamming distance among receivers.
            pairwise_diversity = crowd_receiver.calculate_pairwise_solution_distance()

            # Search-process measure, using true fitness rather than perceived fitness.
            adopted_solution_fitness = (
                np.mean(crowd_receiver.adopted_solution_fitness_history)
                if crowd_receiver.adopted_solution_fitness_history else np.nan
            )

            solver_reset_returns.append([
                breakthrough_fitness,
                breakthrough_rank,
                unique_solution_count,
                pairwise_diversity,
                adopted_solution_fitness,
                adopted_solution_fitness_across_time,
            ])

        # Preserve the two repetition levels: landscape repetition and solver reset.
        return_dict[loop] = solver_reset_returns
    finally:
        sema.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Full factorial visibility simulations")
    parser.add_argument("--landscapes", type=int, default=200,
                        help="Independent landscapes per configuration and K (default: 200)")
    parser.add_argument("--resets", type=int, default=5,
                        help="Independent crowd resets per landscape (default: 5)")
    parser.add_argument("--concurrency", type=int, default=100,
                        help="Maximum parallel landscape workers (default: 100)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Small end-to-end run: 2 extents, 2 onsets, both rules, one K, 2 landscapes, 2 resets")
    parser.add_argument("--dry-run", action="store_true", help="Print planned counts and exit")
    parser.add_argument("--no-trajectories", action="store_true", help="Save CSV only")
    args = parser.parse_args()
    if min(args.landscapes, args.resets, args.concurrency) < 1:
        parser.error("landscapes, resets and concurrency must be positive")

    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    t0 = time.time()

    landscape_iteration = args.landscapes
    solver_reset_num = args.resets  # Independent sender/receiver crowds per landscape.
    search_iteration = 300

    # Binary NK landscape: 2^18 = 4^9, matching the old problem-space size.
    N = 18
    K_list = list(range(9, N))  # K = 9, 10, ..., 17; upper-complexity half.

    # 12/18 = 6/9 = 2/3, matching the old generalists' knowledge coverage.
    # The expected pairwise knowledge overlap is 12^2 / 18 = 8 dimensions.
    knowledge_breadth = 12

    # Full factorial design; the subsequent regression can remain additive.
    performance_selection_list = [0, 1]
    visibility_interval = 10
    visibility_extent_list = [0, 0.01, 0.02, 0.04, 0.06, 0.08,
                              0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    visibility_start_list = [0, 10, 20, 30, 40, 50, 75, 100, 200, 250, 270, 280, 290]
    # Onsets are zero-based, matching the original onset experiment.
    # If the first exposure after step 10 is also desired, add 9 to the list.
    # Retain extent 0.01 for both rules even though sorting a one-sender pool is inert.
    include_search_apart = True

    agent_num = 100
    concurrency = args.concurrency

    if args.smoke_test:
        visibility_extent_list = [0.02, 1.0]
        visibility_start_list = [0, 290]
        K_list = [9]
        landscape_iteration = 2
        solver_reset_num = 2
        concurrency = min(concurrency, 2)

    configurations = list(product(visibility_extent_list, visibility_start_list,
                                  performance_selection_list, K_list))
    factorial_count = len(configurations)
    if include_search_apart:
        # One search-apart configuration per K, not duplicated across onsets/rules.
        configurations.extend((0.0, None, None, K) for K in K_list)
    expected_count = len(configurations) * landscape_iteration * solver_reset_num
    print("Positive-extent configurations (including K): {0}".format(factorial_count), flush=True)
    print("Total configurations (including K and benchmark): {0}".format(len(configurations)), flush=True)
    print("Expected CSV rows: {0:,}; landscape workers: {1:,}".format(
        expected_count, len(configurations) * landscape_iteration), flush=True)
    if args.dry_run:
        raise SystemExit(0)

    # Fresh output folder for each invocation avoids mixing separate runs.
    # The main CSV has one row per solver reset and is ready for regression.
    # The separate pickle files retain each run's original visibility-event trajectory.
    output_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "visibility_extent_onset_selection_results_{0}".format(now.strftime("%Y%m%d_%H%M%S"))
    )
    trajectory_dir = os.path.join(output_dir, "adoption_trajectories")
    os.makedirs(output_dir, exist_ok=False)
    if not args.no_trajectories:
        os.makedirs(trajectory_dir)
    csv_path = os.path.join(output_dir, "visibility_extent_onset_selection_runs.csv")

    fieldnames = [
        "Extent", "Onset", "PerformanceSelection", "K", "landscape_id", "landscape_repetition", "solver_reset",
        "breakthrough_fitness", "breakthrough_rank", "unique_solution_count",
        "pairwise_diversity", "adopted_solution_fitness",
    ]
    landscape_id_counter = 0
    row_count = 0

    with open(csv_path, 'w', newline='', encoding='utf-8') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for visibility_extent, visibility_start, performance_selection, K in configurations:
            manager = mp.Manager()
            return_dict = manager.dict()
            sema = Semaphore(concurrency)
            jobs = []

            try:
                for loop in range(landscape_iteration):
                    # Close completed processes as the experiment runs to avoid
                    # exhausting the operating system's file-descriptor limit.
                    while True:
                        acquired = sema.acquire(timeout=0.5)

                        for index, proc in jobs[:]:
                            if proc.exitcode is not None:
                                proc.join()
                                exitcode = proc.exitcode
                                proc.close()
                                jobs.remove((index, proc))

                                if exitcode != 0:
                                    raise RuntimeError(
                                        "Repetition {0} failed with exit code {1}".format(index, exitcode)
                                    )

                        if acquired:
                            break

                    p = mp.Process(
                        target=func,
                        args=(N, K, agent_num, knowledge_breadth, search_iteration,
                              visibility_extent, visibility_start, visibility_interval,
                              solver_reset_num, loop, return_dict, sema),
                        kwargs=dict(performance_selection=performance_selection)
                    )
                    p.start()
                    jobs.append((loop, p))

                # Collect and close the remaining processes.
                while jobs:
                    for index, proc in jobs[:]:
                        if proc.exitcode is not None:
                            proc.join()
                            exitcode = proc.exitcode
                            proc.close()
                            jobs.remove((index, proc))

                            if exitcode != 0:
                                raise RuntimeError(
                                    "Repetition {0} failed with exit code {1}".format(index, exitcode)
                                )

                    if jobs:
                        time.sleep(0.5)

                if len(return_dict) != landscape_iteration:
                    raise RuntimeError("Missing landscapes: expected {0}, received {1}".format(
                        landscape_iteration, len(return_dict)))

                landscape_returns = [return_dict[index] for index in range(landscape_iteration)]
            finally:
                for index, proc in jobs:
                    if proc.is_alive():
                        proc.terminate()
                for index, proc in jobs:
                    proc.join()
                    proc.close()
                manager.shutdown()

            # Save every outcome from every solver reset; do NOT average across
            # landscapes, solver resets, or levels of K.
            trajectories = []
            for landscape_repetition, solver_results in enumerate(landscape_returns):
                if len(solver_results) != solver_reset_num:
                    raise RuntimeError(
                        "Missing solver resets at landscape {0}: expected {1}, received {2}".format(
                            landscape_repetition, solver_reset_num, len(solver_results))
                    )

                # Each independent landscape is assigned one globally unique ID;
                # its solver resets share that ID (useful for clustered SEs).
                landscape_id = landscape_id_counter
                landscape_id_counter += 1

                for solver_reset, result in enumerate(solver_results):
                    writer.writerow({
                        "Extent": visibility_extent,
                        "Onset": visibility_start,
                        "PerformanceSelection": performance_selection,
                        "K": K,
                        "landscape_id": landscape_id,
                        "landscape_repetition": landscape_repetition,
                        "solver_reset": solver_reset,
                        "breakthrough_fitness": result[0],
                        "breakthrough_rank": result[1],
                        "unique_solution_count": result[2],
                        "pairwise_diversity": result[3],
                        "adopted_solution_fitness": result[4],
                    })
                    row_count += 1
                    if not args.no_trajectories:
                        trajectories.append({
                            "landscape_id": landscape_id,
                            "landscape_repetition": landscape_repetition,
                            "solver_reset": solver_reset,
                            "adopted_solution_fitness_across_time": result[5],
                        })

            # Keep the trajectory (a variable-length array) outside the CSV
            # so the primary data remain compact and rectangular for regression.
            if not args.no_trajectories:
                trajectory_path = os.path.join(
                    trajectory_dir,
                    "extent_{0:.2f}_onset_{1}_selection_{2}_K_{3}.pkl".format(
                        visibility_extent, visibility_start, performance_selection, K)
                )
                with open(trajectory_path, 'wb') as out_file:
                    pickle.dump({
                        "Extent": visibility_extent,
                        "Onset": visibility_start,
                        "PerformanceSelection": performance_selection,
                        "K": K,
                        "visibility_interval": visibility_interval,
                        "trajectories": trajectories,
                    }, out_file, protocol=pickle.HIGHEST_PROTOCOL)

            # Flush each completed configuration, preserving progress if interrupted.
            csv_file.flush()
            print("Saved Extent={0:.2f}, Onset={1}, PerformanceSelection={2}, K={3}: {4} runs".format(
                visibility_extent, visibility_start, performance_selection, K,
                landscape_iteration * solver_reset_num), flush=True)

    if row_count != expected_count:
        raise RuntimeError("Missing observations: expected {0}, saved {1}".format(
            expected_count, row_count))

    t1 = time.time()
    print("Regression data: {0}".format(csv_path))
    if not args.no_trajectories:
        print("Adoption trajectories: {0}".format(trajectory_dir))
    print("Total run-level observations: {0}".format(row_count))
    print(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("Visibility Extent x Onset x Selection with Interval {0}: {1:.2f} hours".format(
        visibility_interval, (t1 - t0) / 3600))
