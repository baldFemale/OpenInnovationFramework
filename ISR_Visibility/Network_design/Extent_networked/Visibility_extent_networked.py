#!/usr/bin/env py39
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName: Visibility_extent_networked.py
# @Software : PyCharm
# Observing PEP 8 coding style

import numpy as np
from Landscape import Landscape
from Crowd import Crowd
import multiprocessing as mp
import time
from multiprocessing import Semaphore
import pickle


def exchange_visible_solutions(crowd):
    """Screen visible peers in a fresh random order until Solver.search accepts."""
    visible_indices = [index for index, agent in enumerate(crowd.agents) if agent.visibility_status]
    if not visible_indices:
        return
    # Freeze the visible states before any solver adopts at this event.
    solution_pool = [crowd.agents[index].state.copy() for index in visible_indices]

    for agent_index, agent in enumerate(crowd.agents):
        for pool_index in np.random.permutation(len(solution_pool)):
            if visible_indices[pool_index] == agent_index:
                continue
            solution = solution_pool[pool_index]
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
         visibility_extent=None, visibility_interval=10, solver_reset_num=1,
         loop=None, return_dict=None, sema=None,
         generative_horizon=30, generative_replications=30,
         generative_sample_size=5, generative_seed=20261119):
    """
    Visibility-extent experiment with a single population of solvers.

    visibility_extent determines the proportion of solvers whose visibility
    status is fixed as True for the whole run. Every visibility interval,
    those solvers disclose their current complete solutions to all other solvers.
    All solvers may learn from the public pool, whether or not they disclose.

    Local search precedes each visibility event. Each solver screens the same
    pre-exposure snapshot in an independently randomized order, skipping its
    own contribution. It adopts the first solution with strictly higher
    perceived fitness, retaining its current solution if none qualifies.
    Newly adopted configurations may be disclosed at the next visibility event.

    solver_reset_num controls how many independent crowds search on the same
    landscape, which is generated once per landscape repetition.
    All dependent variables are measured over the entire crowd.
    """
    try:
        np.random.seed(None)

        if visibility_interval is None:
            visibility_interval = 10
        visibility_interval = int(visibility_interval)
        if visibility_interval < 1:
            raise ValueError("visibility_interval must be a positive integer.")

        if visibility_extent is None or not 0 <= visibility_extent <= 1:
            raise ValueError("visibility_extent must be between 0 and 1.")

        solver_reset_num = int(solver_reset_num)
        if solver_reset_num < 1:
            raise ValueError("solver_reset_num must be a positive integer.")

        # Generate the landscape once, then restart the crowds on the same landscape.
        landscape = Landscape(N=N, K=K)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            # Separate RNG: generative measurement cannot change search trajectories.
            generative_rng = np.random.default_rng(
                [generative_seed, K, loop if loop is not None else 0, solver_reset]
            )
            crowd = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                          landscape=landscape, generative_sample_size=generative_sample_size,
                          generative_rng=generative_rng)

            # Randomly assign public visibility once for this entire run.
            crowd.set_visibility_status(visibility_extent=visibility_extent)

            # Search-process trajectory: cumulative mean true fitness of adopted solutions.
            adopted_solution_fitness_across_time = []

            for period in range(search_iteration):
                # All solvers conduct their own independent local search.
                crowd.search()

                if (period + 1) % visibility_interval == 0:
                    exchange_visible_solutions(crowd)

                    adopted_solution_fitness_across_time.append(
                        np.mean(crowd.adopted_solution_fitness_history)
                        if crowd.adopted_solution_fitness_history else np.nan
                    )

            # DVs are measured on the entire crowd.
            fitness_list = [agent.fitness for agent in crowd.agents]
            fitness_rank_list = [
                landscape.query_fitness_rank(state=agent.state)
                for agent in crowd.agents
            ]

            breakthrough_fitness = max(fitness_list)
            average_final_fitness = float(np.mean(fitness_list))
            breakthrough_rank = min(fitness_rank_list)  # smaller rank means better solution; rank 1 is global best
            global_peak_discovery = breakthrough_rank == 1  # At least one final submission is globally optimal.

            unique_solution_count = crowd.unique_solution_count()

            # Average pairwise normalized Hamming distance among all solvers.
            pairwise_diversity = crowd.calculate_pairwise_solution_distance()

            # Search-process measure for visibility.
            # Solver.search compares cog_fitness. Adoption history records objective fitness.
            adopted_solution_fitness = (
                np.mean(crowd.adopted_solution_fitness_history)
                if crowd.adopted_solution_fitness_history else np.nan
            )

            # Post-run independent continuations do not modify the observed paths.
            generative_potential = crowd.calculate_generative_potential(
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
                global_peak_discovery,
                average_final_fitness,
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

    landscape_iteration = 300
    solver_reset_num = 5  # Fresh crowds per landscape.
    search_iteration = 300

    # Generative potential: H independent local-search opportunities per continuation.
    generative_horizon = 30
    generative_replications = 30  # Independent Monte Carlo continuations per sampled event.
    generative_sample_size = 5  # Uniformly sampled adoptions per run (all if fewer).
    generative_seed = 20261119  # Dedicated RNG; does not seed the original simulation.

    # Binary NK landscape: 2^18 = 4^9, matching the old problem-space size.
    N = 18
    K_list = list(range(9, N))  # K = 9, 10, ..., 17; Upper-complexity half

    # Each solver knows half the dimensions; expected pairwise overlap is 9^2 / 18 = 4.5.
    knowledge_breadth = 9

    # Visibility extent: proportion of solvers whose solutions are publicly visible.
    # visibility_extent = 0.0 means no peer solutions are visible.
    # visibility_extent = 1.0 means all solvers disclose their solutions to all other solvers.
    visibility_extent_list = [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Visibility frequency: public solutions are refreshed every x periods.
    visibility_interval = 10

    # Total crowd size; 0.01 represents one public contributor with 100 solvers.
    agent_num = 100

    # Limit simultaneous workers because high-K landscapes may be memory-heavy.
    # Increase this only if the compute node has sufficient available memory.
    concurrency = 100

    for visibility_extent in visibility_extent_list:
        # DVs
        breakthrough_fitness_across_K = []
        average_final_fitness_across_K = []
        breakthrough_rank_across_K = []
        global_peak_probability_across_K = []
        global_peak_discovery_across_K = []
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
                                                      visibility_extent, visibility_interval, solver_reset_num,
                                                      loop, return_dict, sema),
                                   kwargs=dict(generative_horizon=generative_horizon,
                                               generative_replications=generative_replications,
                                               generative_sample_size=generative_sample_size,
                                               generative_seed=generative_seed))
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

            run_outcomes = np.asarray([item[:5] for item in returns], dtype=float)
            adopted_solution_fitness_trajectories = np.asarray([item[5] for item in returns], dtype=float)
            generative_potential_by_run = np.asarray([item[6] for item in returns], dtype=float)

            # One hit per crowd if any solver holds rank 1 at the end of search.
            # Preserve the landscape/reset grouping before averaging over runs.
            global_peak_discovery_by_run = np.asarray([item[7] for item in returns], dtype=bool).reshape(
                landscape_iteration, solver_reset_num
            )
            global_peak_discovery_across_K.append(global_peak_discovery_by_run)
            global_peak_probability_across_K.append(float(global_peak_discovery_by_run.mean()))

            # The first four DVs are always defined. The visibility-process
            # measure can be np.nan when a run contains no adoption.
            mean_outcomes = run_outcomes[:, :4].mean(axis=0)

            adopted_solution_fitness_mean = (
                np.nan
                if np.all(np.isnan(run_outcomes[:, 4]))
                else np.nanmean(run_outcomes[:, 4])
            )
            # Same aggregation as adopted quality: event mean within each run,
            # then equal-weight mean across runs with at least one adoption.
            generative_potential_mean = (
                np.nan if np.all(np.isnan(generative_potential_by_run))
                else np.nanmean(generative_potential_by_run)
            )

            # Average the cumulative adoption-quality trajectory across landscapes and solver resets.
            if np.all(np.isnan(adopted_solution_fitness_trajectories)):
                adopted_solution_fitness_across_time_mean = adopted_solution_fitness_trajectories[0].tolist()
            else:
                adopted_solution_fitness_across_time_mean = np.nanmean(
                    adopted_solution_fitness_trajectories, axis=0
                ).tolist()

            breakthrough_fitness_across_K.append(mean_outcomes[0])
            average_final_fitness_across_K.append(float(np.mean([item[8] for item in returns])))
            breakthrough_rank_across_K.append(mean_outcomes[1])
            unique_solution_count_across_K.append(mean_outcomes[2])
            pairwise_diversity_across_K.append(mean_outcomes[3])
            adopted_solution_fitness_across_K.append(adopted_solution_fitness_mean)
            adopted_solution_fitness_across_time_across_K.append(
                adopted_solution_fitness_across_time_mean
            )
            generative_potential_across_K.append(generative_potential_mean)

        # Save whole-crowd results across K; suffix distinguishes the networked model.
        with open("visibility_extent_{0}_interval_{1}_breakthrough_fitness_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(breakthrough_fitness_across_K, out_file)

        with open("visibility_extent_{0}_interval_{1}_average_final_fitness_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(average_final_fitness_across_K, out_file)

        with open("visibility_extent_{0}_interval_{1}_breakthrough_rank_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(breakthrough_rank_across_K, out_file)

        with open("visibility_extent_{0}_interval_{1}_global_peak_probability_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(global_peak_probability_across_K, out_file)

        # Both filenames store the same run-level indicators; the evaluator uses global_peak_hits_by_run.
        for measure in ("global_peak_discovery", "global_peak_hits_by_run"):
            filename = (f"visibility_extent_{visibility_extent}_interval_{visibility_interval}_"
                        f"{measure}_across_K_size_{agent_num}_networked")
            with open(filename, 'wb') as out_file:
                pickle.dump(global_peak_discovery_across_K, out_file)

        with open("visibility_extent_{0}_interval_{1}_unique_solution_count_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(unique_solution_count_across_K, out_file)

        with open("visibility_extent_{0}_interval_{1}_pairwise_diversity_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(pairwise_diversity_across_K, out_file)

        with open("visibility_extent_{0}_interval_{1}_adopted_solution_fitness_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(adopted_solution_fitness_across_K, out_file)

        with open("visibility_extent_{0}_interval_{1}_adopted_solution_fitness_across_time_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(adopted_solution_fitness_across_time_across_K, out_file)

        with open("visibility_extent_{0}_interval_{1}_generative_potential_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(generative_potential_across_K, out_file)

    t1 = time.time()
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    print("Networked Visibility Extent with Interval {0}: ".format(visibility_interval),
          time.strftime("%H:%M:%S", time.gmtime(t1 - t0)))
