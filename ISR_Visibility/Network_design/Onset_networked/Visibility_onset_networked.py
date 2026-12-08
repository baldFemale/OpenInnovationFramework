#!/usr/bin/env py39
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName: Visibility_onset_networked.py
# @Software : PyCharm
# Observing PEP 8 coding style

import numpy as np
from Landscape import Landscape
from Crowd import Crowd
import multiprocessing as mp
import time
from multiprocessing import Semaphore
import pickle
import csv


def exchange_visible_solutions(crowd, exposure_rng):
    """Learn from one shuffled, pre-exposure snapshot of public solutions.

    Keep contributor identities so self-exposure can be excluded without
    excluding identical configurations contributed by other solvers.
    The adoption and reservoir-sampling rules mirror Crowd.learn_from_visible_pool.
    """
    visible_snapshot = [
        (index, agent.state.copy())
        for index, agent in enumerate(crowd.agents)
        if agent.visibility_status
    ]
    exposure_rng.shuffle(visible_snapshot)

    # Every solver observes the same snapshot in the same randomized order,
    # excluding only its own contribution. No within-event feedback is allowed.
    for index, agent in enumerate(crowd.agents):
        for contributor_index, solution in visible_snapshot:
            if contributor_index == index:
                continue
            if agent.search(solution=solution):
                crowd.adopted_solution_fitness_history.append(agent.fitness)
                if crowd.generative_sample_size:
                    # Uniform reservoir sampling over all crowd adoption events.
                    count = len(crowd.adopted_solution_fitness_history)
                    event = (agent, agent.state.copy())
                    if len(crowd.generative_samples) < crowd.generative_sample_size:
                        crowd.generative_samples.append(event)
                    else:
                        sample_index = crowd.generative_rng.integers(count)
                        if sample_index < crowd.generative_sample_size:
                            crowd.generative_samples[sample_index] = event
                break


# mp version
def func(N=None, K=None, agent_num=None, knowledge_breadth=None, search_iteration=None,
         visibility_extent=None, visibility_start=0, visibility_interval=10, solver_reset_num=1,
         loop=None, return_dict=None, sema=None,
         generative_horizon=30, generative_replications=30,
         generative_sample_size=5, generative_seed=20261119,
         experiment_seed=20261120):
    """Vary the onset of peer visibility within one searching crowd.

    Each exposure uses a fresh snapshot of the public solvers' current states.
    After visibility_start solo-search periods and another visibility_interval
    local steps, the first exchange occurs. Exchanges repeat at that interval.
    Breakthrough and dispersion use all solvers' final states. The global-peak
    indicator equals one when the best final rank is one.

    Landscape and initial-crowd seeds are matched across onsets. Separate
    random generators control exposure order and generative measurement.
    """
    try:
        if visibility_interval is None:
            visibility_interval = 10
        visibility_interval = int(visibility_interval)
        if visibility_interval < 1:
            raise ValueError("visibility_interval must be a positive integer.")

        solver_reset_num = int(solver_reset_num)
        if solver_reset_num < 1:
            raise ValueError("solver_reset_num must be a positive integer.")

        if search_iteration is None or int(search_iteration) != search_iteration or search_iteration < 1:
            raise ValueError("search_iteration must be a positive integer.")
        if int(visibility_start) != visibility_start or not 0 <= visibility_start <= search_iteration:
            raise ValueError("visibility_start must be an integer between 0 and search_iteration.")
        if visibility_extent is None or not 0 <= visibility_extent <= 1:
            raise ValueError("visibility_extent must be between 0 and 1.")
        search_iteration = int(search_iteration)
        visibility_start = int(visibility_start)

        # Reuse the same landscape seed at each onset.
        landscape_seed = [experiment_seed, N, K, loop if loop is not None else 0]
        np.random.seed(int(np.random.SeedSequence(landscape_seed).generate_state(1)[0]))
        landscape = Landscape(N=N, K=K)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            seed_parts = landscape_seed + [solver_reset]

            # Generate the same initial crowd for this landscape/reset at each onset.
            np.random.seed(int(np.random.SeedSequence(seed_parts + [2]).generate_state(1)[0]))
            generative_rng = np.random.default_rng(
                [generative_seed, K, loop if loop is not None else 0, solver_reset]
            )
            exposure_rng = np.random.default_rng(seed_parts + [3])
            crowd = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                          landscape=landscape, generative_sample_size=generative_sample_size,
                          generative_rng=generative_rng)
            crowd.set_visibility_status(visibility_extent=visibility_extent)

            # Search-process trajectory: cumulative mean true fitness of adopted solutions.
            adopted_solution_fitness_across_time = []

            for period in range(search_iteration):
                # All solvers search locally before any scheduled exchange.
                crowd.search()

                if (period >= visibility_start) and ((period - visibility_start + 1) % visibility_interval == 0):
                    exchange_visible_solutions(crowd, exposure_rng)

                    adopted_solution_fitness_across_time.append(
                        np.mean(crowd.adopted_solution_fitness_history)
                        if crowd.adopted_solution_fitness_history else np.nan
                    )

            # Measure final states across the whole crowd, after any final exposure.
            performance_list = [agent.fitness for agent in crowd.agents]
            fitness_rank_list = [
                landscape.query_fitness_rank(state=agent.state)
                for agent in crowd.agents
            ]

            breakthrough_fitness = max(performance_list)
            breakthrough_rank = min(fitness_rank_list)  # smaller rank means better solution; rank 1 is global best

            # Calculate the number of unique complete solutions among all solvers.
            full_solution_set = set()
            for agent in crowd.agents:
                solution_str = "".join([str(bit) for bit in agent.state])
                full_solution_set.add(solution_str)

            unique_solution_count = len(full_solution_set)

            # Average pairwise normalized Hamming distance among all solvers.
            pairwise_diversity = crowd.calculate_pairwise_solution_distance()

            # Search-process measure for visibility.
            # Use true fitness rather than perceived fitness.
            adopted_solution_fitness = (
                np.mean(crowd.adopted_solution_fitness_history)
                if crowd.adopted_solution_fitness_history else np.nan
            )

            # Standardized post-adoption continuations, independent of visibility timing.
            generative_potential = crowd.calculate_generative_potential(
                horizon=generative_horizon, replications=generative_replications
            )

            adoption_count = len(crowd.adopted_solution_fitness_history)

            solver_reset_returns.append([
                breakthrough_fitness,
                breakthrough_rank,
                unique_solution_count,
                pairwise_diversity,
                adopted_solution_fitness,
                adopted_solution_fitness_across_time,
                generative_potential,
                adoption_count,
            ])

        # One landscape repetition returns solver_reset_num sets of outcomes.
        return_dict[loop] = solver_reset_returns
    finally:
        if sema is not None:
            sema.release()


if __name__ == '__main__':
    import datetime
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    t0 = time.time()

    landscape_iteration = 300
    solver_reset_num = 5  # Fresh crowds per landscape.
    search_iteration = 300

    # Generative potential is evaluated over a fixed continuation horizon.
    generative_horizon = 30
    generative_replications = 30  # Monte Carlo continuations per sampled adoption.
    generative_sample_size = 5  # Uniformly sampled adoption events per run.
    generative_seed = 20261119  # Separate from the original search RNG.

    # Binary NK landscape: 2^18 = 4^9, matching the old problem-space size.
    N = 18
    K_list = list(range(9, N))  # K = 9, 10, ..., 17; Upper-complexity half

    # 12/18 = 6/9 = 2/3, matching the old generalists' knowledge coverage.
    # The expected pairwise knowledge overlap is 12^2 / 18 = 8 dimensions.
    knowledge_breadth = 12

    # All solvers disclose their current solutions at each scheduled exchange.
    visibility_extent = 1.0
    experiment_name = "networked_visibility_onset"
    visibility_start_list = [0, 10, 20, 40, 80, 100, 200, 250, 260, 270, 280, 290]

    # Visibility is evaluated every 10 focal search periods after activation.
    visibility_interval = 10

    # One crowd both contributes and learns.
    agent_num = 100
    concurrency = 100
    experiment_seed = 20261120  # Match landscapes and initial crowds across onsets.

    for visibility_start in visibility_start_list:
        run_rows = []
        # DVs
        breakthrough_fitness_across_K = []
        breakthrough_rank_across_K = []
        global_peak_probability_across_K = []
        global_peak_hits_by_run_across_K = []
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
                    # Otherwise, keeping all Process objects open can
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
                                                      visibility_extent, visibility_start, visibility_interval, solver_reset_num,
                                                      loop, return_dict, sema),
                                    kwargs=dict(generative_horizon=generative_horizon,
                                                generative_replications=generative_replications,
                                                generative_sample_size=generative_sample_size,
                                                generative_seed=generative_seed,
                                                experiment_seed=experiment_seed))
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

            # One hit per crowd when at least one solver finishes at rank 1.
            peak_hits = (arr[:, 1] == 1).reshape(landscape_iteration, solver_reset_num)
            global_peak_hits_by_run_across_K.append(peak_hits)
            global_peak_probability_across_K.append(float(peak_hits.mean()))

            # The first four DVs are always defined. The visibility-process
            # measure can be np.nan when a run contains no adoption.
            means = arr[:, :4].mean(axis=0)

            adopted_solution_fitness_mean = (
                np.nan
                if np.all(np.isnan(arr[:, 4]))
                else np.nanmean(arr[:, 4])
            )

            # Match adopted quality: average within run, then across runs with adoptions.
            generative_potential_mean = (
                np.nan if np.all(np.isnan(generative_potential_arr))
                else np.nanmean(generative_potential_arr)
            )

            # Average the cumulative adoption-quality trajectory across landscapes and solver resets.
            valid_counts = np.sum(~np.isnan(time_series_arr), axis=0)
            adopted_solution_fitness_across_time_mean = np.divide(
                np.nansum(time_series_arr, axis=0), valid_counts,
                out=np.full(time_series_arr.shape[1], np.nan), where=valid_counts > 0
            ).tolist()

            breakthrough_fitness_across_K.append(means[0])
            breakthrough_rank_across_K.append(means[1])
            unique_solution_count_across_K.append(means[2])
            pairwise_diversity_across_K.append(means[3])
            adopted_solution_fitness_across_K.append(adopted_solution_fitness_mean)
            adopted_solution_fitness_across_time_across_K.append(
                adopted_solution_fitness_across_time_mean
            )
            generative_potential_across_K.append(generative_potential_mean)

            # Retain run-level records for landscape-clustered inference and
            # paired comparisons across onset conditions.
            event_count = (search_iteration - visibility_start) // visibility_interval
            first_exposure = visibility_start + visibility_interval if event_count else np.nan
            for loop, landscape_results in enumerate(landscape_returns):
                for solver_reset, item in enumerate(landscape_results):
                    run_rows.append([
                        visibility_start, visibility_extent,
                        visibility_interval, first_exposure, event_count,
                        search_iteration, N, knowledge_breadth, agent_num, experiment_seed,
                        K, loop, solver_reset,
                        *item[:5], item[6], item[7], int(peak_hits[loop, solver_reset]),
                    ])

        # Distinct experiment prefixes prevent overwriting outputs from other designs.
        # Each filename identifies the onset, extent and exchange interval.
        output_prefix = (f"{experiment_name}_start_{visibility_start}_extent_{visibility_extent}"
                         f"_interval_{visibility_interval}")
        output_suffix = f"_across_K_size_{agent_num}"
        for metric, values in (
                ("breakthrough_fitness", breakthrough_fitness_across_K),
                ("breakthrough_rank", breakthrough_rank_across_K),
                ("global_peak_probability", global_peak_probability_across_K),
                ("global_peak_hits_by_run", global_peak_hits_by_run_across_K),
                ("unique_solution_count", unique_solution_count_across_K),
                ("pairwise_diversity", pairwise_diversity_across_K),
                ("adopted_solution_fitness", adopted_solution_fitness_across_K),
                ("adopted_solution_fitness_across_time", adopted_solution_fitness_across_time_across_K),
                ("generative_potential", generative_potential_across_K)):
            with open(f"{output_prefix}_{metric}{output_suffix}", 'wb') as out_file:
                pickle.dump(values, out_file)

        with open(f"{output_prefix}_size_{agent_num}_runs.csv",
                  'w', newline='') as raw_file:
            writer = csv.writer(raw_file)
            writer.writerow([
                'visibility_start', 'visibility_extent',
                'visibility_interval', 'first_exposure_period', 'exposure_count',
                'search_iteration', 'N', 'knowledge_breadth', 'agent_num', 'experiment_seed',
                'K', 'landscape_replication', 'solver_reset',
                'breakthrough_fitness', 'breakthrough_rank', 'unique_solution_count',
                'pairwise_diversity', 'adopted_solution_fitness', 'generative_potential',
                'adoption_count', 'global_peak_hit'
            ])
            writer.writerows(run_rows)

    t1 = time.time()
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    print("{0} with Interval {1}: ".format(experiment_name, visibility_interval),
          time.strftime("%H:%M:%S", time.gmtime(t1 - t0)))
