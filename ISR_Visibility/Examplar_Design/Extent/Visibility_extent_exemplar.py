#!/usr/bin/env py39
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName: Visibility_extent_exemplar.py
# @Software : PyCharm
# Observing PEP 8 coding style

import numpy as np
from Landscape import Landscape
from Crowd import Crowd
import multiprocessing as mp
import time
from multiprocessing import Semaphore
import pickle


# mp version
def func(N=None, K=None, agent_num=None, knowledge_breadth=None, search_iteration=None,
         visibility_extent=None, visibility_interval=10, solver_reset_num=1,
         loop=None, return_dict=None, sema=None,
         generative_horizon=30, generative_replications=30,
         generative_sample_size=5, generative_seed=20261119,
         exemplar_search_iteration=None):
    """
    Exemplar-provision experiment with an external prior-search population
    and a focal recipient crowd on the same NK landscape.

    Stage 1: All external solvers search independently for
    exemplar_search_iteration periods. Only their final complete solutions
    are eligible as exemplars. A randomly chosen fraction (visibility_extent)
    is disclosed; the exemplar pool remains fixed thereafter.

    Stage 2: The focal crowd searches for search_iteration periods. After
    every visibility_interval local-search periods, recipients evaluate the
    same fixed exemplar pool in a freshly shuffled order, following the
    original first-perceived-improvement adoption rule. External solvers
    no longer search or learn during this stage.

    visibility_extent = 0: no exemplars (search-apart benchmark).
    visibility_extent = 1: all external solvers' final solutions are visible.
    Extent counts solver entries, not distinct configurations.

    Each solver reset generates a fresh external population and focal crowd
    on the same landscape. All seven outcomes are measured exclusively on
    the focal recipient crowd; external solvers are not crowd members.
    """
    try:
        np.random.seed(None)

        if visibility_interval is None:
            visibility_interval = 10
        visibility_interval = int(visibility_interval)
        if visibility_interval < 1:
            raise ValueError("visibility_interval must be a positive integer.")

        solver_reset_num = int(solver_reset_num)
        if solver_reset_num < 1:
            raise ValueError("solver_reset_num must be a positive integer.")

        if exemplar_search_iteration is None:
            exemplar_search_iteration = search_iteration
        exemplar_search_iteration = int(exemplar_search_iteration)
        if exemplar_search_iteration < 1:
            raise ValueError("exemplar_search_iteration must be a positive integer.")
        if visibility_extent is None or not 0 <= visibility_extent <= 1:
            raise ValueError("visibility_extent must be between 0 and 1.")

        # Generate the landscape once, then restart the crowds on the same landscape.
        landscape = Landscape(N=N, K=K)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            # Stage 1: External solvers independently generate prior solutions.
            crowd_sender = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                                 landscape=landscape)

            for _ in range(exemplar_search_iteration):
                crowd_sender.search()

            # Stage 2: A fresh focal crowd searches on the same problem.
            # Separate RNG: generative measurement cannot change search trajectories.
            generative_rng = np.random.default_rng(
                [generative_seed, K, loop if loop is not None else 0, solver_reset]
            )
            crowd_receiver = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                                   landscape=landscape, generative_sample_size=generative_sample_size,
                                   generative_rng=generative_rng)

            # Randomly select external solvers once, after their search is complete.
            # Freeze their final solutions; no intermediate solutions are disclosed.
            crowd_sender.set_visibility_status(visibility_extent=visibility_extent)
            exemplar_pool = [agent.state.copy() for agent in crowd_sender.agents
                             if agent.visibility_status]

            # Search-process trajectory: cumulative mean true fitness of adopted exemplars.
            adopted_solution_fitness_across_time = []

            for period in range(search_iteration):
                # Only the focal crowd continues searching.
                crowd_receiver.search()

                if (period + 1) % visibility_interval == 0:
                    # Present the same final exemplars in a fresh random order.
                    # Copy states so learning cannot modify the frozen exemplar pool.
                    crowd_receiver.solution_pool = [solution.copy() for solution in exemplar_pool]
                    np.random.shuffle(crowd_receiver.solution_pool)
                    crowd_receiver.learn_from_visible_pool()

                    adopted_solution_fitness_across_time.append(
                        np.mean(crowd_receiver.adopted_solution_fitness_history)
                        if crowd_receiver.adopted_solution_fitness_history else np.nan
                    )

            # DVs are measured only on the receiver crowd.
            performance_list = [agent.fitness for agent in crowd_receiver.agents]
            fitness_rank_list = [
                landscape.query_fitness_rank(state=agent.state)
                for agent in crowd_receiver.agents
            ]

            breakthrough_fitness = max(performance_list)
            breakthrough_rank = min(fitness_rank_list)  # smaller rank means better solution; rank 1 is global best

            # Calculate the number of unique complete solutions among receiver agents.
            full_solution_set = set()
            for agent in crowd_receiver.agents:
                solution_str = "".join([str(bit) for bit in agent.state])
                full_solution_set.add(solution_str)

            unique_solution_count = len(full_solution_set)

            # Average pairwise normalized Hamming distance among receiver agents.
            pairwise_diversity = crowd_receiver.calculate_pairwise_solution_distance()

            # Search-process measure for visibility.
            # Use true fitness rather than perceived fitness.
            adopted_solution_fitness = (
                np.mean(crowd_receiver.adopted_solution_fitness_history)
                if crowd_receiver.adopted_solution_fitness_history else np.nan
            )

            # Post-run independent continuations do not modify the observed paths.
            generative_potential = crowd_receiver.calculate_generative_potential(
                horizon=generative_horizon, replications=generative_replications
            )

            solver_reset_returns.append([
                breakthrough_fitness,
                breakthrough_rank,
                unique_solution_count,
                pairwise_diversity,
                adopted_solution_fitness,
                adopted_solution_fitness_across_time,
                generative_potential,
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

    landscape_iteration = 400
    solver_reset_num = 5  # Fresh sender/receiver crowds per landscape. Set to 1 for the original design.
    search_iteration = 300  # Focal crowd search periods.
    exemplar_search_iteration = search_iteration  # Prior external search periods.

    # Generative potential: H independent local-search opportunities per continuation.
    generative_horizon = 30
    generative_replications = 30  # Independent Monte Carlo continuations per sampled event.
    generative_sample_size = 5  # Uniformly sampled adoptions per run (all if fewer).
    generative_seed = 20261119  # Dedicated RNG; does not seed the original simulation.

    # Binary NK landscape: 2^18 = 4^9, matching the old problem-space size.
    N = 18
    K_list = list(range(9, N))  # K = 9, 10, ..., 17; Upper-complexity half

    # 12/18 = 6/9 = 2/3, matching the old generalists' knowledge coverage.
    # The expected pairwise knowledge overlap is 12^2 / 18 = 8 dimensions.
    knowledge_breadth = 12

    # Exemplar extent: proportion of external final solutions disclosed.
    # visibility_extent = 0.0 means no exemplars; 1.0 means all exemplars.
    visibility_extent_list = [0.0, 0.01, 0.02, 0.04, 0.08,
                              0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Frequency of evaluating the fixed exemplar pool (every x focal periods).
    visibility_interval = 10

    # 100 external solvers and 100 focal solvers; 0.01 exposes one exemplar.
    agent_num = 100

    # Limit simultaneous workers because high-K landscapes may be memory-heavy.
    # Increase this only if the compute node has sufficient available memory.
    concurrency = 100

    for visibility_extent in visibility_extent_list:
        # DVs
        breakthrough_fitness_across_K = []
        breakthrough_rank_across_K = []
        unique_solution_count_across_K = []
        pairwise_diversity_across_K = []
        adopted_solution_fitness_across_K = []
        adopted_solution_fitness_across_time_across_K = []
        generative_potential_across_K = []

        for K in K_list:
            manager = mp.Manager()
            return_dict = manager.dict()
            sema = Semaphore(concurrency)
            jobs = []

            try:
                for loop in range(landscape_iteration):
                    # Close completed processes as the experiment runs.
                    # Otherwise, keeping all 600 Process objects open can
                    # exhaust the operating system's file-descriptor limit.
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

                    p = mp.Process(target=func, args=(N, K, agent_num, knowledge_breadth, search_iteration,
                                                      visibility_extent, visibility_interval, solver_reset_num,
                                                      loop, return_dict, sema),
                                   kwargs=dict(generative_horizon=generative_horizon,
                                               generative_replications=generative_replications,
                                               generative_sample_size=generative_sample_size,
                                               generative_seed=generative_seed,
                                                exemplar_search_iteration=exemplar_search_iteration))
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
            # Each landscape contributes the same number of solver resets.
            returns = [item for landscape_results in landscape_returns for item in landscape_results]
            if len(returns) != landscape_iteration * solver_reset_num:
                raise RuntimeError("Missing solver resets: expected {0}, received {1}".format(
                    landscape_iteration * solver_reset_num, len(returns)))

            arr = np.asarray([item[:5] for item in returns], dtype=float)  # shape: (landscape_iteration * solver_reset_num, 5)
            time_series_arr = np.asarray([item[5] for item in returns], dtype=float)
            generative_potential_arr = np.asarray([item[6] for item in returns], dtype=float)

            # The first four DVs are always defined. The visibility-process
            # measure can be np.nan when a run contains no adoption.
            means = arr[:, :4].mean(axis=0)

            adopted_solution_fitness_mean = (
                np.nan
                if np.all(np.isnan(arr[:, 4]))
                else np.nanmean(arr[:, 4])
            )
            # Same aggregation as adopted quality: event mean within each run,
            # then equal-weight mean across runs with at least one adoption.
            generative_potential_mean = (
                np.nan if np.all(np.isnan(generative_potential_arr))
                else np.nanmean(generative_potential_arr)
            )

            # Average the cumulative adoption-quality trajectory across landscapes and solver resets.
            if np.all(np.isnan(time_series_arr)):
                adopted_solution_fitness_across_time_mean = time_series_arr[0].tolist()
            else:
                adopted_solution_fitness_across_time_mean = np.nanmean(time_series_arr, axis=0).tolist()

            breakthrough_fitness_across_K.append(means[0])
            breakthrough_rank_across_K.append(means[1])
            unique_solution_count_across_K.append(means[2])
            pairwise_diversity_across_K.append(means[3])
            adopted_solution_fitness_across_K.append(adopted_solution_fitness_mean)
            adopted_solution_fitness_across_time_across_K.append(
                adopted_solution_fitness_across_time_mean
            )
            generative_potential_across_K.append(generative_potential_mean)

        # Save results separately from the dynamic-visibility experiment.
        with open("exemplar_visibility_extent_{0}_interval_{1}_breakthrough_fitness_across_K_size_{2}_prior_steps_{3}".format(
                visibility_extent, visibility_interval, agent_num, exemplar_search_iteration), 'wb') as out_file:
            pickle.dump(breakthrough_fitness_across_K, out_file)

        with open("exemplar_visibility_extent_{0}_interval_{1}_breakthrough_rank_across_K_size_{2}_prior_steps_{3}".format(
                visibility_extent, visibility_interval, agent_num, exemplar_search_iteration), 'wb') as out_file:
            pickle.dump(breakthrough_rank_across_K, out_file)

        with open("exemplar_visibility_extent_{0}_interval_{1}_unique_solution_count_across_K_size_{2}_prior_steps_{3}".format(
                visibility_extent, visibility_interval, agent_num, exemplar_search_iteration), 'wb') as out_file:
            pickle.dump(unique_solution_count_across_K, out_file)

        with open("exemplar_visibility_extent_{0}_interval_{1}_pairwise_diversity_across_K_size_{2}_prior_steps_{3}".format(
                visibility_extent, visibility_interval, agent_num, exemplar_search_iteration), 'wb') as out_file:
            pickle.dump(pairwise_diversity_across_K, out_file)

        with open("exemplar_visibility_extent_{0}_interval_{1}_adopted_solution_fitness_across_K_size_{2}_prior_steps_{3}".format(
                visibility_extent, visibility_interval, agent_num, exemplar_search_iteration), 'wb') as out_file:
            pickle.dump(adopted_solution_fitness_across_K, out_file)

        with open("exemplar_visibility_extent_{0}_interval_{1}_adopted_solution_fitness_across_time_across_K_size_{2}_prior_steps_{3}".format(
                visibility_extent, visibility_interval, agent_num, exemplar_search_iteration), 'wb') as out_file:
            pickle.dump(adopted_solution_fitness_across_time_across_K, out_file)

        with open("exemplar_visibility_extent_{0}_interval_{1}_generative_potential_across_K_size_{2}_prior_steps_{3}".format(
                visibility_extent, visibility_interval, agent_num, exemplar_search_iteration), 'wb') as out_file:
            pickle.dump(generative_potential_across_K, out_file)

    t1 = time.time()
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    print("Exemplar Visibility Extent with Interval {0}: ".format(visibility_interval),
          time.strftime("%H:%M:%S", time.gmtime(t1 - t0)))
