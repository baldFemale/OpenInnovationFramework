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
import csv
import random
from pathlib import Path


def seed_stage(simulation_seed, K, loop, solver_reset, stage):
    """Common random seeds across extent and sender-knowledge conditions."""
    seed = int(np.random.SeedSequence(
        [simulation_seed, K, loop, solver_reset, stage]
    ).generate_state(1)[0])
    np.random.seed(seed)
    random.seed(seed)


# mp version
def func(N=None, K=None, agent_num=None, knowledge_breadth=None, search_iteration=None,
         visibility_extent=None, visibility_interval=10, solver_reset_num=1,
         loop=None, return_dict=None, sema=None,
         generative_horizon=30, generative_replications=30,
         generative_sample_size=5, generative_seed=20261119,
         exemplar_search_iteration=None, sender_knowledge_breadth=None,
         simulation_seed=20261207, exemplar_count=None):
    """
    Exemplar-provision experiment with an external prior-search population
    and a focal recipient crowd on the same NK landscape.

    Stage 1: Generate agent_num distinct, non-global-peak final solutions.
    Each candidate has the same generation breadth and prior search horizon.
    Replace rank-1 and duplicate configurations with fresh independent draws.
    Disclose the first exemplar_count solutions from a common random ordering
    of this pool. The disclosed solutions stay fixed during recipient search.

    Stage 2: The focal crowd searches for search_iteration periods. After
    every visibility_interval local-search periods, recipients evaluate the
    same fixed exemplar pool in a freshly shuffled order, following the
    original first-perceived-improvement adoption rule. External solvers
    no longer search or learn during this stage.

    exemplar_count = 0 gives the searching-apart benchmark; agent_num gives full
    provision. visibility_extent is accepted for compatibility with earlier callers.

    Each solver reset generates a fresh external population and focal crowd
    on the same landscape. The two primary outcomes are the best final recipient
    rank and whether any recipient holds the global peak at the end of search.
    All focal outcomes exclude external solvers and diagnostic continuations.
    Exemplar-generation breadth can differ from recipient knowledge breadth.
    Diagnostics compare the objective fitness and landscape ranks of both groups.
    Common stage seeds match landscapes, initial focal crowds, and prior search
    across visibility extents if the underlying classes use seeded RNGs.
    """
    try:
        landscape_index = loop if loop is not None else 0
        seed_stage(simulation_seed, K, landscape_index, 0, 0)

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
        if not 1 <= agent_num <= 2 ** N - 1:
            raise ValueError("The full pool must fit within the non-peak binary configurations.")
        if visibility_extent is not None:
            if not 0 <= visibility_extent <= 1:
                raise ValueError("visibility_extent must be between 0 and 1.")
            legacy_count = int(round(agent_num * visibility_extent))
            if exemplar_count is None:
                exemplar_count = legacy_count
            elif exemplar_count != legacy_count:
                raise ValueError("exemplar_count and visibility_extent specify different counts.")
        if not isinstance(exemplar_count, (int, np.integer)) or not 0 <= exemplar_count <= agent_num:
            raise ValueError("exemplar_count must be an integer from 0 through agent_num.")

        if sender_knowledge_breadth is None:
            sender_knowledge_breadth = knowledge_breadth
        if not 1 <= sender_knowledge_breadth <= N:
            raise ValueError("sender_knowledge_breadth must be between 1 and N.")

        # Generate the landscape once, then restart the crowds on the same landscape.
        landscape = Landscape(N=N, K=K)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            # Stage 1: External solvers independently generate prior solutions.
            seed_stage(simulation_seed, K, landscape_index, solver_reset, 1)
            eligible_exemplar_agents = []
            rank_by_state = {}
            excluded_global_peak_count = 0
            excluded_duplicate_count = 0
            # Initial draws and replacements use the same landscape, breadth and horizon.
            for _batch in range(101):  # Initial batch plus up to 100 replacement batches.
                missing = agent_num - len(eligible_exemplar_agents)
                candidates = Crowd(N=N, agent_num=missing, knowledge_breadth=sender_knowledge_breadth,
                                   landscape=landscape)
                for _ in range(exemplar_search_iteration):
                    candidates.search()
                for agent in candidates.agents:
                    state = tuple(agent.state)
                    if state in rank_by_state:
                        excluded_duplicate_count += 1
                        continue
                    rank = landscape.query_fitness_rank(state=agent.state)
                    if rank == 1:
                        excluded_global_peak_count += 1
                        continue
                    rank_by_state[state] = rank
                    eligible_exemplar_agents.append(agent)
                if len(eligible_exemplar_agents) == agent_num:
                    break
            else:
                raise RuntimeError(
                    f"Only {len(eligible_exemplar_agents)} of {agent_num} unique non-peak "
                    f"exemplars were generated (K={K}, landscape={landscape_index}, "
                    f"reset={solver_reset}, generation breadth={sender_knowledge_breadth})."
                )

            # Stage 2: A fresh focal crowd searches on the same problem.
            # Separate RNG: generative measurement cannot change search trajectories.
            generative_rng = np.random.default_rng(
                [generative_seed, K, loop if loop is not None else 0, solver_reset]
            )
            # Recipient initialization is independent of sender search and visibility.
            seed_stage(simulation_seed, K, landscape_index, solver_reset, 2)
            crowd_receiver = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                                   landscape=landscape, generative_sample_size=generative_sample_size,
                                   generative_rng=generative_rng)

            # The same shuffled pool supplies nested sets across provision counts.
            seed_stage(simulation_seed, K, landscape_index, solver_reset, 3)
            visible_indices = np.random.permutation(agent_num)[:exemplar_count]
            visible_exemplar_agents = [eligible_exemplar_agents[index] for index in visible_indices]
            exemplar_pool = [agent.state.copy() for agent in visible_exemplar_agents]

            # Objective quality of all eligible and visible exemplars (after filtering).
            # Use the same agent.fitness convention as the original recipient outcomes.
            sender_fitness_list = [agent.fitness for agent in eligible_exemplar_agents]
            visible_exemplar_fitness_list = [agent.fitness for agent in visible_exemplar_agents]
            mean_exemplar_fitness = np.mean(sender_fitness_list)
            best_exemplar_fitness = max(sender_fitness_list)
            mean_visible_exemplar_fitness = (np.mean(visible_exemplar_fitness_list)
                                             if visible_exemplar_fitness_list else np.nan)
            best_visible_exemplar_fitness = (max(visible_exemplar_fitness_list)
                                             if visible_exemplar_fitness_list else np.nan)

            best_exemplar_rank = min(rank_by_state.values())
            mean_exemplar_rank = np.mean(list(rank_by_state.values()))
            if best_exemplar_rank <= 1:
                raise RuntimeError("Global peak present in the eligible exemplar pool.")
            visible_exemplar_states = {tuple(state) for state in exemplar_pool}
            if len(visible_exemplar_states) != exemplar_count:
                raise RuntimeError("Disclosed unique exemplar count differs from the requested count.")
            visible_ranks = [rank_by_state[tuple(state)] for state in exemplar_pool]
            best_visible_exemplar_rank = min(visible_ranks) if visible_ranks else np.nan
            mean_visible_exemplar_rank = np.mean(visible_ranks) if visible_ranks else np.nan
            if exemplar_pool and best_visible_exemplar_rank <= 1:
                raise RuntimeError("Global peak present in the visible exemplar pool.")

            # Separate the start of focal search from sender generation and pool selection.
            seed_stage(simulation_seed, K, landscape_index, solver_reset, 4)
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

            mean_recipient_fitness = np.mean(performance_list)
            mean_recipient_rank = np.mean(fitness_rank_list)
            breakthrough_fitness = max(performance_list)
            breakthrough_rank = min(fitness_rank_list)  # smaller rank means better solution; rank 1 is global best
            global_peak_discovery = int(breakthrough_rank == 1)  # Primary DV: at least one recipient holds the global optimum at the end of search.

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
                mean_exemplar_fitness,
                best_exemplar_fitness,
                mean_visible_exemplar_fitness,
                best_visible_exemplar_fitness,
                mean_recipient_fitness,
                breakthrough_fitness - best_visible_exemplar_fitness,
                (float(breakthrough_fitness > best_visible_exemplar_fitness)
                 if visible_exemplar_fitness_list else np.nan),
                breakthrough_fitness - best_exemplar_fitness,
                float(breakthrough_fitness > best_exemplar_fitness),
                best_exemplar_rank,
                best_visible_exemplar_rank,
                float(any(rank == breakthrough_rank and tuple(agent.state) in visible_exemplar_states
                          for agent, rank in zip(crowd_receiver.agents, fitness_rank_list))),
                len(crowd_receiver.adopted_solution_fitness_history),
                global_peak_discovery,
                excluded_global_peak_count,
                len(exemplar_pool),
                len(visible_exemplar_states),
                excluded_duplicate_count,
                mean_exemplar_rank,
                mean_visible_exemplar_rank,
                mean_recipient_rank,
                mean_recipient_fitness - mean_visible_exemplar_fitness,
                mean_visible_exemplar_rank - mean_recipient_rank,
                best_visible_exemplar_rank - breakthrough_rank,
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
    knowledge_breadth = 12  # Fixed recipient knowledge breadth.
    # Exemplar generation: breadth 6 is primary; breadth 14 is the robustness condition.
    sender_knowledge_breadth_list = [6, 14]
    simulation_seed = 20261207

    # Keep the unique-pool experiment separate from earlier entry-based runs.
    output_dir = Path("unique_exemplar_counts_seed_{0}".format(simulation_seed))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Diagnostics appended to each run, in the same order as in func().
    diagnostic_names = [
        "mean_exemplar_fitness", "best_exemplar_fitness",
        "mean_visible_exemplar_fitness", "best_visible_exemplar_fitness",
        "mean_recipient_fitness", "fitness_gain_over_visible_exemplars",
        "probability_surpass_visible_exemplars", "fitness_gain_over_all_exemplars",
        "probability_surpass_all_exemplars",
        "best_exemplar_rank", "best_visible_exemplar_rank",
        "probability_best_recipient_is_visible_exemplar", "adoption_count",
        "global_peak_discovery",  # Primary binary DV; mean across runs is the discovery probability.
        "excluded_global_peak_count", "visible_exemplar_count",
        "unique_visible_exemplar_count", "excluded_duplicate_count",
        "mean_exemplar_rank", "mean_visible_exemplar_rank", "mean_recipient_rank",
        "mean_fitness_gain_over_visible_exemplars", "mean_rank_gain_over_visible_exemplars",
        "best_rank_gain_over_visible_exemplars",
    ]

    # These contrasts are computed in the parent process against matched v=0 runs.
    paired_names = [
        "search_apart_breakthrough_fitness", "search_apart_breakthrough_rank",
        "search_apart_mean_recipient_fitness", "search_apart_pairwise_diversity",
        "fitness_gain_over_search_apart", "rank_gain_over_search_apart",
        "probability_outperform_search_apart", "probability_underperform_search_apart",
        "inheritance_only_fitness", "inheritance_only_rank",
        "fitness_gain_over_inheritance_only", "rank_gain_over_inheritance_only",
        "probability_surpass_inheritance_only",
        "mean_exemplar_fitness_minus_search_apart_mean",
        "best_visible_exemplar_fitness_minus_search_apart_best",
        "best_exemplar_fitness_minus_search_apart_best",
        "search_apart_global_peak_discovery",
        "global_peak_discovery_gain_over_search_apart",
        "search_apart_mean_recipient_rank", "rank_gain_with_exemplar_retained",
    ]

    # The manipulated quantity is the number of distinct exemplars disclosed.
    exemplar_count_list = [0, 2, 4, 8, 10, 20, 40, 60, 80, 100]
    visibility_interval = 10
    agent_num = 100  # Size of the eligible exemplar pool and of the focal crowd.

    # Limit simultaneous workers because high-K landscapes may be memory-heavy.
    # Increase this only if the compute node has sufficient available memory.
    concurrency = 100

    # v=0 must be evaluated first so each treatment can reuse its matched baseline.
    if exemplar_count_list[0] != 0:
        raise ValueError("exemplar_count_list must start with the searching-apart count 0.")

    for sender_knowledge_breadth in sender_knowledge_breadth_list:
        search_apart_across_K = {}
        sender_reference_across_K = {}
        analysis_role = "primary" if sender_knowledge_breadth == 6 else "robustness"
        print(f"{analysis_role}: generation breadth {sender_knowledge_breadth}, "
              f"recipient breadth {knowledge_breadth}", flush=True)
        for exemplar_count in exemplar_count_list:
            # Retain the original filename convention and CSV extent for existing readers.
            visibility_extent = exemplar_count / agent_num
            # DVs
            breakthrough_fitness_across_K = []
            breakthrough_rank_across_K = []
            unique_solution_count_across_K = []
            pairwise_diversity_across_K = []
            adopted_solution_fitness_across_K = []
            adopted_solution_fitness_across_time_across_K = []
            generative_potential_across_K = []
            diagnostics_across_K = {name: [] for name in diagnostic_names + paired_names}
            run_rows = []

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

                        p = mp.Process(target=func, args=(N, K, agent_num, knowledge_breadth, search_iteration),
                                       kwargs=dict(exemplar_count=exemplar_count, visibility_interval=visibility_interval,
                                                   solver_reset_num=solver_reset_num, loop=loop,
                                                   return_dict=return_dict, sema=sema,
                                                   generative_horizon=generative_horizon,
                                                   generative_replications=generative_replications,
                                                   generative_sample_size=generative_sample_size,
                                                   generative_seed=generative_seed,
                                                   exemplar_search_iteration=exemplar_search_iteration,
                                                   sender_knowledge_breadth=sender_knowledge_breadth,
                                                   simulation_seed=simulation_seed))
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
                diagnostic_arr = np.asarray([item[7:] for item in returns], dtype=float)
                for index, name in enumerate(diagnostic_names):
                    values = diagnostic_arr[:, index]
                    diagnostics_across_K[name].append(
                        np.nan if np.all(np.isnan(values)) else np.nanmean(values)
                    )

                # Match each treatment run to its v=0 counterpart using K, landscape
                # index, and solver reset. All arrays are flattened in the same order.
                sender_reference = diagnostic_arr[:, [
                    diagnostic_names.index(name) for name in
                    ("mean_exemplar_fitness", "best_exemplar_fitness", "best_exemplar_rank",
                     "excluded_global_peak_count", "excluded_duplicate_count", "mean_exemplar_rank")
                ]]
                if exemplar_count == 0:
                    search_apart_across_K[K] = np.column_stack((
                        arr[:, 0], arr[:, 1],
                        diagnostic_arr[:, diagnostic_names.index("mean_recipient_fitness")],
                        arr[:, 3],
                        diagnostic_arr[:, diagnostic_names.index("global_peak_discovery")],
                        diagnostic_arr[:, diagnostic_names.index("mean_recipient_rank")],
                    ))
                    sender_reference_across_K[K] = sender_reference.copy()
                elif not np.array_equal(sender_reference, sender_reference_across_K[K]):
                    raise RuntimeError("Exemplar pools are not reproducible across extents. "
                                       "Check the random generators in Landscape and Crowd.")

                baseline = search_apart_across_K[K]
                (baseline_fitness, baseline_rank, baseline_mean, baseline_dispersion,
                 baseline_peak, baseline_mean_rank) = baseline.T
                discovered_peak = diagnostic_arr[:, diagnostic_names.index("global_peak_discovery")]
                visible_best = diagnostic_arr[:, diagnostic_names.index("best_visible_exemplar_fitness")]
                visible_rank = diagnostic_arr[:, diagnostic_names.index("best_visible_exemplar_rank")]
                all_best = diagnostic_arr[:, diagnostic_names.index("best_exemplar_fitness")]
                all_mean = diagnostic_arr[:, diagnostic_names.index("mean_exemplar_fitness")]

                # An inheritance-only benchmark pools independent focal final
                # solutions with visible exemplars, without further joint search.
                inheritance_fitness = np.fmax(baseline_fitness, visible_best)
                inheritance_rank = np.fmin(baseline_rank, visible_rank)
                paired_arr = np.column_stack((
                    baseline_fitness, baseline_rank, baseline_mean, baseline_dispersion,
                    arr[:, 0] - baseline_fitness, baseline_rank - arr[:, 1],
                    (arr[:, 1] < baseline_rank).astype(float),
                    (arr[:, 1] > baseline_rank).astype(float),
                    inheritance_fitness, inheritance_rank,
                    arr[:, 0] - inheritance_fitness, inheritance_rank - arr[:, 1],
                    (arr[:, 1] < inheritance_rank).astype(float),
                    all_mean - baseline_mean,
                    visible_best - baseline_fitness,
                    all_best - baseline_fitness,
                    baseline_peak, discovered_peak - baseline_peak,
                    baseline_mean_rank,
                    # Best-rank gain if both crowds can retain the same visible exemplar.
                    inheritance_rank - np.fmin(arr[:, 1], visible_rank),
                ))
                for index, name in enumerate(paired_names):
                    values = paired_arr[:, index]
                    diagnostics_across_K[name].append(
                        np.nan if np.all(np.isnan(values)) else np.nanmean(values)
                    )

                # Preserve run-level outcomes for paired contrasts and landscape-
                # clustered inference. Each row is one focal crowd, not one solver.
                for index in range(len(returns)):
                    loop, solver_reset = divmod(index, solver_reset_num)
                    run_rows.append([
                        simulation_seed, K, loop, solver_reset, sender_knowledge_breadth,
                        knowledge_breadth, visibility_extent, exemplar_count, analysis_role,
                        *arr[index], generative_potential_arr[index],
                        *diagnostic_arr[index], *paired_arr[index],
                    ])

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

            # Save run-level data separately for each condition.
            run_filename = ("exemplar_visibility_extent_{0}_interval_{1}_runs_size_{2}"
                            "_prior_steps_{3}_sender_knowledge_{4}_receiver_knowledge_{5}.csv".format(
                                visibility_extent, visibility_interval, agent_num,
                                exemplar_search_iteration, sender_knowledge_breadth, knowledge_breadth))
            with open(output_dir / run_filename, "w", newline="") as out_file:
                writer = csv.writer(out_file)
                writer.writerow([
                    "simulation_seed", "K", "landscape_index", "solver_reset",
                    "sender_knowledge_breadth", "receiver_knowledge_breadth", "visibility_extent",
                    "exemplar_count", "analysis_role",
                    "breakthrough_fitness", "breakthrough_rank", "unique_solution_count",
                    "pairwise_diversity", "adopted_solution_fitness", "generative_potential",
                    *diagnostic_names, *paired_names,
                ])
                writer.writerows(run_rows)

            # Preserve the original across-K pickle output format.
            with open(output_dir / "exemplar_visibility_extent_{0}_interval_{1}_breakthrough_fitness_across_K_size_{2}_prior_steps_{3}_sender_knowledge_{4}_receiver_knowledge_{5}".format(
                    visibility_extent, visibility_interval, agent_num, exemplar_search_iteration,
                    sender_knowledge_breadth, knowledge_breadth), 'wb') as out_file:
                pickle.dump(breakthrough_fitness_across_K, out_file)

            with open(output_dir / "exemplar_visibility_extent_{0}_interval_{1}_breakthrough_rank_across_K_size_{2}_prior_steps_{3}_sender_knowledge_{4}_receiver_knowledge_{5}".format(
                    visibility_extent, visibility_interval, agent_num, exemplar_search_iteration,
                    sender_knowledge_breadth, knowledge_breadth), 'wb') as out_file:
                pickle.dump(breakthrough_rank_across_K, out_file)

            with open(output_dir / "exemplar_visibility_extent_{0}_interval_{1}_unique_solution_count_across_K_size_{2}_prior_steps_{3}_sender_knowledge_{4}_receiver_knowledge_{5}".format(
                    visibility_extent, visibility_interval, agent_num, exemplar_search_iteration,
                    sender_knowledge_breadth, knowledge_breadth), 'wb') as out_file:
                pickle.dump(unique_solution_count_across_K, out_file)

            with open(output_dir / "exemplar_visibility_extent_{0}_interval_{1}_pairwise_diversity_across_K_size_{2}_prior_steps_{3}_sender_knowledge_{4}_receiver_knowledge_{5}".format(
                    visibility_extent, visibility_interval, agent_num, exemplar_search_iteration,
                    sender_knowledge_breadth, knowledge_breadth), 'wb') as out_file:
                pickle.dump(pairwise_diversity_across_K, out_file)

            with open(output_dir / "exemplar_visibility_extent_{0}_interval_{1}_adopted_solution_fitness_across_K_size_{2}_prior_steps_{3}_sender_knowledge_{4}_receiver_knowledge_{5}".format(
                    visibility_extent, visibility_interval, agent_num, exemplar_search_iteration,
                    sender_knowledge_breadth, knowledge_breadth), 'wb') as out_file:
                pickle.dump(adopted_solution_fitness_across_K, out_file)

            with open(output_dir / "exemplar_visibility_extent_{0}_interval_{1}_adopted_solution_fitness_across_time_across_K_size_{2}_prior_steps_{3}_sender_knowledge_{4}_receiver_knowledge_{5}".format(
                    visibility_extent, visibility_interval, agent_num, exemplar_search_iteration,
                    sender_knowledge_breadth, knowledge_breadth), 'wb') as out_file:
                pickle.dump(adopted_solution_fitness_across_time_across_K, out_file)

            with open(output_dir / "exemplar_visibility_extent_{0}_interval_{1}_generative_potential_across_K_size_{2}_prior_steps_{3}_sender_knowledge_{4}_receiver_knowledge_{5}".format(
                    visibility_extent, visibility_interval, agent_num, exemplar_search_iteration,
                    sender_knowledge_breadth, knowledge_breadth), 'wb') as out_file:
                pickle.dump(generative_potential_across_K, out_file)

            # Same aggregation as Visibility_extent_global_peak.py: the mean of
            # the binary final-state indicator across all runs for each K.
            # Keep the existing final-state probability filename as an alias.
            diagnostics_across_K["probability_global_peak"] = diagnostics_across_K["global_peak_discovery"]

            # Save each diagnostic with the same across-K format as the original DVs.
            for name, values in diagnostics_across_K.items():
                with open(output_dir / "exemplar_visibility_extent_{0}_interval_{1}_{2}_across_K_size_{3}_prior_steps_{4}_sender_knowledge_{5}_receiver_knowledge_{6}".format(
                        visibility_extent, visibility_interval, name, agent_num, exemplar_search_iteration,
                        sender_knowledge_breadth, knowledge_breadth), 'wb') as out_file:
                    pickle.dump(values, out_file)

    t1 = time.time()
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    print("Exemplar Visibility Extent with Interval {0}: ".format(visibility_interval),
          time.strftime("%H:%M:%S", time.gmtime(t1 - t0)))
