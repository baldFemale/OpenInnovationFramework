#!/usr/bin/env py39
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName: Searching_apart_crowd_size.py
# @Software : PyCharm
# Observing PEP 8 coding style

import numpy as np
from Landscape import Landscape
from Crowd import Crowd
import multiprocessing as mp
import time
from multiprocessing import Semaphore
import pickle


def matched_crowd_size(visibility_extent, base_size=100):
    """
    Searching-apart crowd size matched to one visibility extent.

    base_size receivers plus the senders that would be visible at this extent,
    counted exactly as Crowd.set_visibility_status() counts them:
    int(round(visibility_extent * agent_num)). E.g., 0.1 -> 110, 1.0 -> 200.
    """
    if visibility_extent < 0 or visibility_extent > 1:
        raise ValueError("visibility_extent must be between 0 and 1.")
    return base_size + int(round(visibility_extent * base_size))


# mp version
def func(N=None, K=None, crowd_size=None, knowledge_breadth=None, search_iteration=None,
         solver_reset_num=1, loop=None, return_dict=None, sema=None):
    """
    Searching-apart counterpart of the visibility-extent experiment.

    One crowd of crowd_size bounded-knowledge solvers searches independently:
    no visibility and no learning. Each solver has the same local search
    (search_iteration periods) as senders and receivers in Visibility_extent.py.

    crowd_size = 100 + round(100 * visibility_extent): the 100 receivers plus
    the visible senders, now all searching apart. At extent 0 this is the same
    100-solver crowd as the receivers at visibility_extent = 0.

    Landscape generation, solver type and solver_reset_num logic are the same
    as in Visibility_extent.py. DVs use the same definitions as the receiver
    DVs at indices 0-3 of the extent script, measured on the whole crowd.
    """
    try:
        np.random.seed(None)

        solver_reset_num = int(solver_reset_num)
        if solver_reset_num < 1:
            raise ValueError("solver_reset_num must be a positive integer.")

        # Generate the landscape once, then restart the crowd on the same landscape.
        landscape = Landscape(N=N, K=K)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            crowd = Crowd(N=N, agent_num=crowd_size, knowledge_breadth=knowledge_breadth,
                          landscape=landscape)

            for period in range(search_iteration):
                # Every solver searches on its own; nobody sees anybody else.
                crowd.search()

            performance_list = [agent.fitness for agent in crowd.agents]
            fitness_rank_list = [
                landscape.query_fitness_rank(state=agent.state)
                for agent in crowd.agents
            ]

            breakthrough_fitness = max(performance_list)
            breakthrough_rank = min(fitness_rank_list)  # smaller rank means better solution; rank 1 is global best

            # Number of unique complete solutions in the crowd (grows with crowd size).
            unique_solution_count = crowd.unique_solution_count()

            # Average pairwise normalized Hamming distance in the crowd.
            pairwise_diversity = crowd.calculate_pairwise_solution_distance()

            solver_reset_returns.append([
                breakthrough_fitness,
                breakthrough_rank,
                unique_solution_count,
                pairwise_diversity,
            ])

        # One landscape repetition returns solver_reset_num sets of outcomes.
        return_dict[loop] = solver_reset_returns
    finally:
        sema.release()


if __name__ == '__main__':
    import datetime
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    t0 = time.time()

    # Same settings as Visibility_extent.py.
    landscape_iteration = 400
    solver_reset_num = 5  # Fresh crowds per landscape.
    search_iteration = 300

    N = 18
    K_list = list(range(9, N))  # K = 9, 10, ..., 17; Upper-complexity half
    knowledge_breadth = 12

    # Same list as the extent experiment; each extent maps to one crowd size.
    visibility_extent_list = [0.0, 0.01, 0.02, 0.04, 0.08,
                              0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Receiver crowd size (agent_num) in the extent experiment.
    base_size = 100

    # Limit simultaneous workers because high-K landscapes may be memory-heavy.
    # Increase this only if the compute node has sufficient available memory.
    concurrency = 100

    for visibility_extent in visibility_extent_list:
        crowd_size = matched_crowd_size(visibility_extent, base_size)
        print("visibility_extent {0} -> searching-apart crowd size {1}".format(
            visibility_extent, crowd_size))

        # DVs
        breakthrough_fitness_across_K = []
        breakthrough_rank_across_K = []
        unique_solution_count_across_K = []
        pairwise_diversity_across_K = []
        # Per-run raw values for confidence intervals:
        # K -> array (runs, 6): [loop, solver_reset, breakthrough_fitness,
        #                        breakthrough_rank, unique_solution_count, pairwise_diversity]
        per_run_by_K = {}

        for K in K_list:
            manager = mp.Manager()
            return_dict = manager.dict()
            sema = Semaphore(concurrency)
            jobs = []

            try:
                for loop in range(landscape_iteration):
                    # Close completed processes as the experiment runs.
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

                    p = mp.Process(target=func, args=(N, K, crowd_size, knowledge_breadth, search_iteration,
                                                      solver_reset_num, loop, return_dict, sema))
                    p.start()
                    jobs.append((loop, p))

                # Collect and close the processes that are still running.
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
                    raise RuntimeError("Missing results: expected {0}, received {1}".format(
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

            # Flatten the two repetition layers into individual runs for averaging.
            returns = [item for landscape_results in landscape_returns for item in landscape_results]
            if len(returns) != landscape_iteration * solver_reset_num:
                raise RuntimeError("Missing solver resets: expected {0}, received {1}".format(
                    landscape_iteration * solver_reset_num, len(returns)))

            arr = np.asarray(returns, dtype=float)  # shape: (landscape_iteration * solver_reset_num, 4)
            means = arr.mean(axis=0)  # All four DVs are always defined.

            breakthrough_fitness_across_K.append(means[0])
            breakthrough_rank_across_K.append(means[1])
            unique_solution_count_across_K.append(means[2])
            pairwise_diversity_across_K.append(means[3])

            # Rows follow the flattened run order of `returns`.
            per_run_by_K[K] = np.asarray([
                [loop_index, reset_index] + list(item)
                for loop_index, landscape_results in enumerate(landscape_returns)
                for reset_index, item in enumerate(landscape_results)
            ], dtype=float)

        # Save results across K. "extent_{v}" names the matched visibility extent;
        # "size_{n}" is the searching-apart crowd size.
        with open("searching_apart_extent_{0}_breakthrough_fitness_across_K_size_{1}".format(
                visibility_extent, crowd_size), 'wb') as out_file:
            pickle.dump(breakthrough_fitness_across_K, out_file)

        with open("searching_apart_extent_{0}_breakthrough_rank_across_K_size_{1}".format(
                visibility_extent, crowd_size), 'wb') as out_file:
            pickle.dump(breakthrough_rank_across_K, out_file)

        with open("searching_apart_extent_{0}_unique_solution_count_across_K_size_{1}".format(
                visibility_extent, crowd_size), 'wb') as out_file:
            pickle.dump(unique_solution_count_across_K, out_file)

        with open("searching_apart_extent_{0}_pairwise_diversity_across_K_size_{1}".format(
                visibility_extent, crowd_size), 'wb') as out_file:
            pickle.dump(pairwise_diversity_across_K, out_file)

        with open("searching_apart_extent_{0}_per_run_by_K_size_{1}".format(
                visibility_extent, crowd_size), 'wb') as out_file:
            pickle.dump(per_run_by_K, out_file)

    t1 = time.time()
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    print("Searching Apart across Crowd Size: ",
          time.strftime("%H:%M:%S", time.gmtime(t1 - t0)))
