#!/usr/bin/env py39
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName: Visibility_knowledge_breadth.py
# @Software : PyCharm
# Observing PEP 8 coding style

import numpy as np
from Landscape import Landscape
from Crowd import Crowd
import multiprocessing as mp
import time
from multiprocessing import Semaphore
from itertools import product
from math import comb
import pickle
import csv


def assign_unique_knowledge_sets(crowd, knowledge_breadth):
    """Use as many distinct knowledge sets as possible at each knowledge breadth."""
    M = min(crowd.agent_num, comb(crowd.N, knowledge_breadth))

    # Sorting makes different permutations of the same domains a single set.
    knowledge_sets = set()
    while len(knowledge_sets) < M:
        domains = np.random.choice(crowd.N, knowledge_breadth, replace=False)
        knowledge_sets.add(tuple(sorted(domains.tolist())))

    ordered_sets = sorted(knowledge_sets)
    group_size, remainder = divmod(crowd.agent_num, M)
    assignments = ordered_sets * group_size
    if remainder:
        # Choose distinct sets for one extra solver each, leaving divisible cases unchanged.
        extra_indices = np.random.choice(M, size=remainder, replace=False)
        assignments.extend(ordered_sets[i] for i in extra_indices)
    np.random.shuffle(assignments)
    for agent, domains in zip(crowd.agents, assignments):
        agent.knowledge_domain = list(domains)
        # Keep the original starting state and refresh its perceived fitness.
        agent.cog_fitness = agent.landscape.query_scoped_fitness(
            state=agent.state, knowledge_domain=agent.knowledge_domain
        )
        agent.cog_fitness_across_time[0] = agent.cog_fitness

    # Diagnostic: mean number of shared domains over all unordered solver pairs.
    # A domain known by n solvers contributes n(n-1)/2 shared pairs.
    counts = np.bincount(np.ravel(assignments), minlength=crowd.N)
    return np.sum(counts * (counts - 1)) / (crowd.agent_num * (crowd.agent_num - 1))


def exchange_visible_solutions(crowd, exposure_rng):
    """Screen visible peers in a fresh random order until Solver.search accepts."""
    visible_indices = [index for index, agent in enumerate(crowd.agents) if agent.visibility_status]
    if not visible_indices:
        return
    # Freeze the visible states before any solver adopts at this event.
    solution_pool = [crowd.agents[index].state.copy() for index in visible_indices]

    for agent_index, agent in enumerate(crowd.agents):
        for pool_index in exposure_rng.permutation(len(solution_pool)):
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
         generative_sample_size=5, generative_seed=20261119,
         visibility_start=100, experiment_seed=20261120):
    """
    Vary the number of problem dimensions known by each solver (B).

    Each reset assigns M = min(agent_num, C(N, B)) distinct knowledge sets
    as evenly as possible and holds them fixed throughout search.
    Compare searching apart (extent 0) with full visibility (extent 1).
    The first exchange follows local search in period visibility_start +
    visibility_interval, with subsequent exchanges every visibility_interval.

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

        # Match landscapes across knowledge breadths and visibility conditions.
        landscape_seed = [experiment_seed, N, K, loop if loop is not None else 0]
        np.random.seed(np.random.SeedSequence(landscape_seed).generate_state(1)[0])
        landscape = Landscape(N=N, K=K)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            # Match initial solutions and knowledge assignments across the two conditions.
            seed_parts = landscape_seed + [solver_reset]
            np.random.seed(np.random.SeedSequence(seed_parts + [2]).generate_state(1)[0])
            # Separate RNG: generative measurement cannot change search trajectories.
            generative_rng = np.random.default_rng(
                [generative_seed, K, loop if loop is not None else 0, solver_reset]
            )
            crowd = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                          landscape=landscape, generative_sample_size=generative_sample_size,
                          generative_rng=generative_rng)

            knowledge_overlap = assign_unique_knowledge_sets(crowd, knowledge_breadth)
            crowd.set_visibility_status(visibility_extent=visibility_extent)

            # Keep local search draws paired even when only one crowd exchanges solutions.
            np.random.seed(seed_parts + [1])
            exposure_rng = np.random.default_rng(seed_parts + [3])

            # Search-process trajectory: cumulative mean true fitness of adopted solutions.
            adopted_solution_fitness_across_time = []

            for period in range(search_iteration):
                # All solvers conduct their own independent local search.
                crowd.search()

                if period >= visibility_start and (period - visibility_start + 1) % visibility_interval == 0:
                    exchange_visible_solutions(crowd, exposure_rng)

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
                knowledge_overlap,
            ])

        # One landscape repetition returns solver_reset_num sets of outcomes.
        return_dict[loop] = solver_reset_returns
    finally:
        sema.release()


def plot_gains(N, knowledge_breadth_list, visibility_start, visibility_interval, agent_num):
    """Read the saved outcomes so the figures can be redrawn without repeating the search."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    rank_gain_list = []
    peak_gain_list = []
    summary = []
    for knowledge_breadth in knowledge_breadth_list:
        prefix = f"knowledge_breadth_{knowledge_breadth}_start_{visibility_start}_"
        rank = {}
        peak = {}
        for visibility_extent in [0.0, 1.0]:
            filename = prefix + f"visibility_extent_{visibility_extent}_interval_{visibility_interval}_"
            with open(filename + f"breakthrough_rank_by_run_across_K_size_{agent_num}_networked", 'rb') as in_file:
                rank[visibility_extent] = np.asarray(pickle.load(in_file), dtype=float)
            with open(filename + f"global_peak_hits_by_run_across_K_size_{agent_num}_networked", 'rb') as in_file:
                peak[visibility_extent] = np.asarray(pickle.load(in_file), dtype=float)

        # Arrays are indexed by K, landscape, and solver reset. Pair runs before averaging.
        # Lower ranks and higher peak probabilities favor visibility.
        rank_gain = (rank[0.0] - rank[1.0]).mean(axis=2)
        peak_gain = (peak[1.0] - peak[0.0]).mean(axis=2)
        rank_gain_list.append(rank_gain)
        peak_gain_list.append(peak_gain)
        M = min(agent_num, comb(N, knowledge_breadth))
        summary.append([knowledge_breadth, M, rank[0.0].mean(), rank[1.0].mean(), rank_gain.mean(),
                        peak[0.0].mean(), peak[1.0].mean(), peak_gain.mean()])

    with open("Visibility_gains_across_knowledge_breadth.csv", 'w', newline='') as out_file:
        writer = csv.writer(out_file)
        writer.writerow(["knowledge_breadth", "M", "rank_apart", "rank_visibility", "rank_gain",
                         "peak_probability_apart", "peak_probability_visibility", "peak_probability_gain"])
        writer.writerows(summary)

    # Keep probabilities in the data files and show their difference in percentage points.
    for gains, ylabel, filename in [
        (np.asarray(rank_gain_list), "Gain in best solution rank (positions)", "Best_rank_gain"),
        (100 * np.asarray(peak_gain_list), "Gain in peak probability (percentage points)", "Global_peak_gain")
    ]:
        # Give each K equal weight. The five resets share one landscape.
        mean_gain = gains.mean(axis=(1, 2))
        fig, ax = plt.subplots(figsize=(7.2, 5.0))
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.35)
        ax.tick_params(axis='both', labelsize=11)
        ax.set_xticks(knowledge_breadth_list)
        ax.set_xlabel("Knowledge breadth (number of dimensions)", fontweight='bold', fontsize=12)
        ax.set_ylabel(ylabel, fontweight='bold', fontsize=12)
        # Keep the large rank loss at B = 1 and the small gains near full knowledge visible.
        note = "Positive values favor visibility."
        if filename == "Best_rank_gain" and np.max(np.abs(mean_gain)) > 100:
            ax.set_yscale('symlog', linthresh=5, linscale=1)
            ticks = [5, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000]
            ax.yaxis.set_major_locator(FixedLocator([-t for t in reversed(ticks)] + [0] + ticks))
            ax.minorticks_off()
            note += " The rank scale is linear within ±5 positions and logarithmic beyond."
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda y, _: '0' if y == 0 else f'{y:+,g}'.replace('-', '−')))
        ax.axhline(0, color='gray', linestyle='--', linewidth=1.5, zorder=1)
        ax.plot(knowledge_breadth_list, mean_gain, color='black', linewidth=2.5, marker='o',
                markersize=7, markerfacecolor='white', markeredgewidth=1.5, zorder=3)

        # Pointwise 95% Monte Carlo intervals across independent landscapes within each K.
        if gains.shape[2] > 1:
            variance_by_K = gains.var(axis=2, ddof=1) / gains.shape[2]
            standard_error = np.sqrt(variance_by_K.sum(axis=1)) / gains.shape[1]
            ax.errorbar(knowledge_breadth_list, mean_gain, yerr=1.96 * standard_error,
                        fmt='none', ecolor='black', capsize=4, lw=1.2, capthick=1.2, zorder=2)
            note += "\nBars show pointwise 95% Monte Carlo intervals."
        # Label the two endpoints where the sign of a small gain can be hard to see.
        for index, offset, align in [(0, (10, -9), 'left'), (-1, (-10, -9), 'right')]:
            value = mean_gain[index]
            label = f'{value:+,.2f}' if filename == "Best_rank_gain" else f'{value:+.3f}'
            ax.annotate(label.replace('-', '−'), (knowledge_breadth_list[index], value),
                        xytext=offset, textcoords='offset points', ha=align, va='top', fontsize=10)
        ax.margins(x=0.05, y=0.08)
        fig.tight_layout()
        fig.text(0.5, -0.01, note, fontsize=9, color='0.25', ha='center', va='top')
        fig.savefig(filename + "_across_knowledge_breadth.png", dpi=300, bbox_inches='tight', transparent=True)
        plt.close(fig)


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

    agent_num = 100
    knowledge_breadth_list = list(range(1, N + 1))  # Each solver knows B = 1, 2, ..., 18 dimensions.
    # M = 18 at B = 1 or 17, M = 100 at B = 2 through 16, and M = 1 at B = 18.

    # Searching apart versus full visibility with random ordering and delayed onset.
    visibility_extent_list = [0.0, 1.0]
    visibility_start = 100  # First exchange after local search in period 110.
    visibility_interval = 10
    experiment_seed = 20261120  # Matched landscapes and crowds across visibility conditions.

    # Limit simultaneous workers because high-K landscapes may be memory-heavy.
    # Increase this only if the compute node has sufficient available memory.
    concurrency = 100

    for knowledge_breadth, visibility_extent in product(knowledge_breadth_list, visibility_extent_list):
        knowledge_overlap_across_K = []
        # DVs
        breakthrough_fitness_across_K = []
        breakthrough_rank_across_K = []
        breakthrough_rank_by_run_across_K = []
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
                                               generative_seed=generative_seed,
                                               visibility_start=visibility_start,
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

            run_outcomes = np.asarray([item[:5] for item in returns], dtype=float)
            # Keep the same landscape and reset order as the peak indicators for paired comparisons.
            breakthrough_rank_by_run_across_K.append(
                run_outcomes[:, 1].astype(int).reshape(landscape_iteration, solver_reset_num)
            )
            adopted_solution_fitness_trajectories = np.asarray([item[5] for item in returns], dtype=float)
            generative_potential_by_run = np.asarray([item[6] for item in returns], dtype=float)

            # One hit per crowd if any solver holds rank 1 at the end of search.
            # Preserve the landscape/reset grouping before averaging over runs.
            global_peak_discovery_by_run = np.asarray([item[7] for item in returns], dtype=bool).reshape(
                landscape_iteration, solver_reset_num
            )
            global_peak_discovery_across_K.append(global_peak_discovery_by_run)
            global_peak_probability_across_K.append(float(global_peak_discovery_by_run.mean()))
            knowledge_overlap_across_K.append(float(np.mean([item[8] for item in returns])))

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
            breakthrough_rank_across_K.append(mean_outcomes[1])
            unique_solution_count_across_K.append(mean_outcomes[2])
            pairwise_diversity_across_K.append(mean_outcomes[3])
            adopted_solution_fitness_across_K.append(adopted_solution_fitness_mean)
            adopted_solution_fitness_across_time_across_K.append(
                adopted_solution_fitness_across_time_mean
            )
            generative_potential_across_K.append(generative_potential_mean)

        # Different knowledge breadths can have the same number of distinct sets.
        prefix = f"knowledge_breadth_{knowledge_breadth}_start_{visibility_start}_"
        with open(prefix + "visibility_extent_{0}_interval_{1}_knowledge_overlap_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(knowledge_overlap_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_breakthrough_fitness_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(breakthrough_fitness_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_breakthrough_rank_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(breakthrough_rank_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_breakthrough_rank_by_run_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(breakthrough_rank_by_run_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_global_peak_probability_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(global_peak_probability_across_K, out_file)

        # Both filenames store the same run-level indicators; the evaluator uses global_peak_hits_by_run.
        for measure in ("global_peak_discovery", "global_peak_hits_by_run"):
            filename = (f"visibility_extent_{visibility_extent}_interval_{visibility_interval}_"
                        f"{measure}_across_K_size_{agent_num}_networked")
            with open(prefix + filename, 'wb') as out_file:
                pickle.dump(global_peak_discovery_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_unique_solution_count_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(unique_solution_count_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_pairwise_diversity_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(pairwise_diversity_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_adopted_solution_fitness_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(adopted_solution_fitness_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_adopted_solution_fitness_across_time_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(adopted_solution_fitness_across_time_across_K, out_file)

        with open(prefix + "visibility_extent_{0}_interval_{1}_generative_potential_across_K_size_{2}_networked".format(
                visibility_extent, visibility_interval, agent_num), 'wb') as out_file:
            pickle.dump(generative_potential_across_K, out_file)

    plot_gains(N, knowledge_breadth_list, visibility_start, visibility_interval, agent_num)

    t1 = time.time()
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    print("Knowledge Breadth with Visibility Interval {0}: ".format(visibility_interval),
          time.strftime("%H:%M:%S", time.gmtime(t1 - t0)))
