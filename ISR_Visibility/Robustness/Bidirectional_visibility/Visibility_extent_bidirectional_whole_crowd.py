#!/usr/bin/env py39
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName: Visibility_extent_bidirectional_whole_crowd.py
# @Software : PyCharm
# Observing PEP 8 coding style

import csv
import multiprocessing as mp
import pickle
import time
from multiprocessing import Semaphore

import numpy as np
from Landscape import Landscape
from Crowd import Crowd


# Seven primary outcomes across the entire crowd (both populations).
OUTCOME_NAMES = (
    'breakthrough_fitness',
    'breakthrough_rank',
    'unique_solution_count',
    'pairwise_diversity',
    'adopted_solution_fitness',
    'adopted_solution_fitness_across_time',
    'generative_potential',
)


def exchange_visible_solutions(crowd_sender, crowd_receiver, reverse_rng):
    """Exchange pre-exposure snapshots in both directions.

    This is the bidirectional mechanism from Visibility_extent_bidirectional.py.
    All visible solutions are captured before either crowd learns, so adoption
    in one group cannot change what is exposed to the other at this event.
    Reverse sampling uses its dedicated RNG; the implementation also works
    with Crowd.py versions whose get_visible_pool() has no rng argument.
    """
    crowd_sender.get_visible_pool()
    sender_snapshot = [solution.copy() for solution in crowd_sender.solution_pool]
    receiver_snapshot = [agent.state.copy() for agent in crowd_receiver.agents
                         if agent.visibility_status]
    reverse_rng.shuffle(receiver_snapshot)

    crowd_receiver.solution_pool = sender_snapshot
    crowd_sender.solution_pool = receiver_snapshot

    crowd_receiver.learn_from_visible_pool()
    crowd_sender.learn_from_visible_pool()


def calculate_whole_crowd_dispersion(agents):
    """Mean normalized Hamming distance over all distinct unordered agent pairs.

    Includes sender-sender, receiver-receiver and sender-receiver pairs.
    Identical configurations belonging to different agents are included as
    zero-distance pairs, as in Crowd.calculate_pairwise_solution_distance().
    """
    if len(agents) <= 1:
        return 0.0
    states = np.asarray([agent.state for agent in agents])
    i, j = np.triu_indices(len(agents), k=1)
    return float(np.mean(states[i] != states[j]))


def calculate_whole_crowd_adoption_quality(crowd_sender, crowd_receiver):
    """Mean true fitness over all adoptions in both directions (NaN if none)."""
    sender_history = crowd_sender.adopted_solution_fitness_history
    receiver_history = crowd_receiver.adopted_solution_fitness_history
    count = len(sender_history) + len(receiver_history)
    if count == 0:
        return np.nan
    return (np.sum(sender_history) + np.sum(receiver_history)) / count


def calculate_whole_crowd_generative_potential(crowd_sender, crowd_receiver,
                                               sample_size, horizon,
                                               replications, rng):
    """Uniformly sample up to sample_size adoption events across both crowds.

    Each Crowd maintains its existing uniform reservoir of up to sample_size
    events. A hypergeometric draw allocates the pooled sample between crowds
    in proportion to their actual event counts, followed by uniform draws
    without replacement from the corresponding reservoirs. This gives a
    uniform sample from the combined adoption history, with the original
    total continuation budget (not sample_size per population).
    """
    sender_count = len(crowd_sender.adopted_solution_fitness_history)
    receiver_count = len(crowd_receiver.adopted_solution_fitness_history)
    sample_num = min(sample_size, sender_count + receiver_count)
    if sample_num == 0:
        return np.nan

    # Reservoir sizes must agree with the number of recorded adoptions.
    if (len(crowd_sender.generative_samples) != min(sample_size, sender_count)
            or len(crowd_receiver.generative_samples) != min(sample_size, receiver_count)):
        raise RuntimeError('Generative reservoirs do not match adoption histories.')

    sender_sample_num = int(rng.hypergeometric(sender_count, receiver_count, sample_num))
    receiver_sample_num = sample_num - sender_sample_num
    samples = []
    for crowd, count in ((crowd_sender, sender_sample_num),
                         (crowd_receiver, receiver_sample_num)):
        if count:
            indices = rng.choice(len(crowd.generative_samples), size=count, replace=False)
            samples.extend(crowd.generative_samples[index] for index in indices)

    # Same independent post-adoption continuation estimator as Crowd.py.
    return float(np.mean([
        agent.estimate_generative_potential(
            starting_state=state, horizon=horizon,
            replications=replications, rng=rng
        )
        for agent, state in samples
    ]))


def func(N=None, K=None, agent_num=None, knowledge_breadth=None,
         search_iteration=None, visibility_extent=None, visibility_interval=10,
         solver_reset_num=1, loop=None, return_dict=None, sema=None,
         generative_horizon=30, generative_replications=30,
         generative_sample_size=5, generative_seed=20261119,
         reverse_visibility_seed=20261120, experiment_seed=None):
    """Visibility extent with bidirectional imitation and whole-crowd outcomes.

    Each of two equally sized populations contains agent_num solvers. A fixed,
    randomly chosen fraction of each population discloses its current solution
    to the opposite population every visibility_interval periods. All solvers
    can adopt, regardless of their own visibility status. Both directions use
    pre-adoption snapshots and the original first-improvement learning rule.

    Extent 0: all 2 * agent_num solvers search independently.
    Extent 1: every solver is visible to every solver in the opposite population
    (not a complete network within each population).

    All seven primary outcomes are measured over both populations combined.
    Each landscape is generated once and shared by the solver resets.
    """
    try:
        if experiment_seed is None:
            np.random.seed(None)
        else:
            # Use the same landscape and initial solver seeds across extents.
            landscape_seed = np.random.SeedSequence(
                [experiment_seed, N, K, loop if loop is not None else 0]
            ).generate_state(1)[0]
            np.random.seed(int(landscape_seed))

        if visibility_interval is None:
            visibility_interval = 10
        visibility_interval = int(visibility_interval)
        if visibility_interval < 1:
            raise ValueError('visibility_interval must be a positive integer.')
        if visibility_extent is None or not 0 <= visibility_extent <= 1:
            raise ValueError('visibility_extent must be between 0 and 1.')
        solver_reset_num = int(solver_reset_num)
        if solver_reset_num < 1:
            raise ValueError('solver_reset_num must be a positive integer.')
        if generative_sample_size < 0 or int(generative_sample_size) != generative_sample_size:
            raise ValueError('generative_sample_size must be a nonnegative integer.')
        generative_sample_size = int(generative_sample_size)

        landscape = Landscape(N=N, K=K)
        solver_reset_seeds = np.random.randint(
            0, 2 ** 32, size=solver_reset_num, dtype=np.uint32
        )
        solver_reset_returns = []

        for solver_reset, reset_seed in enumerate(solver_reset_seeds):
            np.random.seed(int(reset_seed))
            # Dedicated measurement RNGs: recording adoptions does not consume
            # the original search RNG or alter the search trajectories.
            seed_parts = [generative_seed, K, loop if loop is not None else 0, solver_reset]
            sender_generative_rng = np.random.default_rng(seed_parts + [0])
            receiver_generative_rng = np.random.default_rng(seed_parts + [1])
            pooled_generative_rng = np.random.default_rng(seed_parts + [2])

            crowd_sender = Crowd(
                N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                landscape=landscape, generative_sample_size=generative_sample_size,
                generative_rng=sender_generative_rng
            )
            crowd_receiver = Crowd(
                N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                landscape=landscape, generative_sample_size=generative_sample_size,
                generative_rng=receiver_generative_rng
            )

            # Keep the original outward visibility assignment. Independently
            # select the same number of visible receivers for reverse exposure.
            crowd_sender.set_visibility_status(visibility_extent=visibility_extent)
            reverse_rng = np.random.default_rng(
                [reverse_visibility_seed, K, loop if loop is not None else 0, solver_reset]
            )
            visible_num = int(round(visibility_extent * agent_num))
            visible_receiver_indices = set(reverse_rng.choice(
                agent_num, size=visible_num, replace=False
            ).tolist())
            for index, agent in enumerate(crowd_receiver.agents):
                agent.visibility_status = index in visible_receiver_indices

            adopted_solution_fitness_across_time = []
            for period in range(search_iteration):
                crowd_sender.search()
                crowd_receiver.search()

                if (period + 1) % visibility_interval == 0:
                    exchange_visible_solutions(crowd_sender, crowd_receiver, reverse_rng)
                    adopted_solution_fitness_across_time.append(
                        calculate_whole_crowd_adoption_quality(crowd_sender, crowd_receiver)
                    )

            # All outcomes concern the entire crowd, not just recipients.
            all_agents = crowd_sender.agents + crowd_receiver.agents
            performance_list = [agent.fitness for agent in all_agents]
            fitness_rank_list = [
                landscape.query_fitness_rank(state=agent.state)
                for agent in all_agents
            ]
            breakthrough_fitness = max(performance_list)
            breakthrough_rank = min(fitness_rank_list)  # Rank 1 is best.

            full_solution_set = set()
            for agent in all_agents:
                solution_str = ''.join([str(bit) for bit in agent.state])
                full_solution_set.add(solution_str)
            unique_solution_count = len(full_solution_set)

            pairwise_diversity = calculate_whole_crowd_dispersion(all_agents)
            adopted_solution_fitness = calculate_whole_crowd_adoption_quality(
                crowd_sender, crowd_receiver
            )
            generative_potential = calculate_whole_crowd_generative_potential(
                crowd_sender, crowd_receiver, generative_sample_size,
                generative_horizon, generative_replications, pooled_generative_rng
            )

            solver_reset_returns.append([
                breakthrough_fitness,
                breakthrough_rank,
                unique_solution_count,
                pairwise_diversity,
                adopted_solution_fitness,
                adopted_solution_fitness_across_time,
                generative_potential,
                len(crowd_receiver.adopted_solution_fitness_history),
                len(crowd_sender.adopted_solution_fitness_history),
            ])

        return_dict[loop] = solver_reset_returns
    finally:
        if sema is not None:
            sema.release()


def aggregate_condition(returns):
    """Preserve the original across-run averaging for all seven whole-crowd outcomes."""
    arr = np.asarray([item[:5] for item in returns], dtype=float)
    time_series_arr = np.asarray([item[5] for item in returns], dtype=float)
    generative_potential_arr = np.asarray([item[6] for item in returns], dtype=float)
    means = arr[:, :4].mean(axis=0)

    adopted_mean = (
        np.nan if np.all(np.isnan(arr[:, 4])) else np.nanmean(arr[:, 4])
    )
    generative_mean = (
        np.nan if np.all(np.isnan(generative_potential_arr))
        else np.nanmean(generative_potential_arr)
    )

    # Use per-column available-case means, preserving NaN when no adoptions.
    if np.all(np.isnan(time_series_arr)):
        trajectory = time_series_arr[0].tolist()
    else:
        with np.errstate(invalid='ignore'):
            valid_counts = np.sum(~np.isnan(time_series_arr), axis=0)
            trajectory = np.divide(
                np.nansum(time_series_arr, axis=0),
                valid_counts,
                out=np.full(time_series_arr.shape[1], np.nan),
                where=valid_counts > 0
            ).tolist()

    return dict(zip(OUTCOME_NAMES, [
        means[0], means[1], means[2], means[3], adopted_mean,
        trajectory, generative_mean
    ]))


def main():
    import datetime
    print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    t0 = time.time()

    # Retain the bidirectional experiment settings; extent is the only focal IV.
    landscape_iteration = 200
    solver_reset_num = 5
    search_iteration = 300

    generative_horizon = 30
    generative_replications = 30
    generative_sample_size = 5
    generative_seed = 20261119

    N = 18
    K_list = list(range(9, N))
    knowledge_breadth = 9
    agent_num = 100  # 100 senders and 100 receivers; each pool can have 0..100 solutions.
    visibility_extent_list = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    visibility_interval = 10
    concurrency = 100

    # Reproducible landscapes, matched solver initialization and search draws.
    # Use None to restore the original nonreproducible landscape initialization.
    experiment_seed = 20261120
    reverse_visibility_seed = 20261120

    for visibility_extent in visibility_extent_list:
        results_across_K = {outcome: [] for outcome in OUTCOME_NAMES}

        # Run-level records retain landscape/reset IDs for clustered inference.
        # size denotes the number of solvers per population (total = 2 * size).
        raw_filename = (
            'visibility_extent_{0}_interval_{1}_bidirectional_1_whole_crowd_size_{2}_runs.csv'
            .format(visibility_extent, visibility_interval, agent_num)
        )
        with open(raw_filename, 'w', newline='') as raw_file:
            writer = csv.writer(raw_file)
            writer.writerow([
                'visibility_extent', 'visibility_interval', 'K',
                'landscape_replication', 'solver_reset', 'bidirectional_visibility',
                'total_crowd_size',
                'breakthrough_fitness', 'breakthrough_rank',
                'unique_solution_count', 'pairwise_diversity',
                'adopted_solution_fitness', 'generative_potential',
                'receiver_adoption_count', 'sender_adoption_count', 'total_adoption_count',
            ])

            for K in K_list:
                manager = mp.Manager()
                return_dict = manager.dict()
                sema = Semaphore(concurrency)
                jobs = []

                try:
                    for loop in range(landscape_iteration):
                        # Reap exited workers throughout the run to avoid OS FD limits.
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
                                            'Repetition {0} failed with exit code {1}'
                                            .format(index, exitcode)
                                        )

                            if acquired:
                                break

                        p = mp.Process(
                            target=func,
                            args=(N, K, agent_num, knowledge_breadth,
                                  search_iteration, visibility_extent,
                                  visibility_interval, solver_reset_num,
                                  loop, return_dict, sema),
                            kwargs=dict(
                                generative_horizon=generative_horizon,
                                generative_replications=generative_replications,
                                generative_sample_size=generative_sample_size,
                                generative_seed=generative_seed,
                                reverse_visibility_seed=reverse_visibility_seed,
                                experiment_seed=experiment_seed,
                            )
                        )
                        p.start()
                        jobs.append((loop, p))

                    while jobs:
                        for index, proc in jobs[:]:
                            if proc.exitcode is not None:
                                proc.join()
                                exitcode = proc.exitcode
                                proc.close()
                                jobs.remove((index, proc))
                                if exitcode != 0:
                                    raise RuntimeError(
                                        'Repetition {0} failed with exit code {1}'
                                        .format(index, exitcode)
                                    )
                        if jobs:
                            time.sleep(0.5)

                    if len(return_dict) != landscape_iteration:
                        raise RuntimeError('Missing results: expected {0}, received {1}'.format(
                            landscape_iteration, len(return_dict)
                        ))
                    landscape_returns = [
                        return_dict[index] for index in range(landscape_iteration)
                    ]
                finally:
                    for index, proc in jobs:
                        if proc.is_alive():
                            proc.terminate()
                    for index, proc in jobs:
                        proc.join()
                        proc.close()
                    manager.shutdown()

                returns = [
                    result for landscape_results in landscape_returns
                    for result in landscape_results
                ]
                expected = landscape_iteration * solver_reset_num
                if len(returns) != expected:
                    raise RuntimeError('Missing solver resets: expected {0}, received {1}'.format(
                        expected, len(returns)
                    ))
                aggregated = aggregate_condition(returns)
                for outcome in OUTCOME_NAMES:
                    results_across_K[outcome].append(aggregated[outcome])

                for loop, landscape_results in enumerate(landscape_returns):
                    for solver_reset, item in enumerate(landscape_results):
                        writer.writerow([
                            visibility_extent, visibility_interval, K,
                            loop, solver_reset, 1, 2 * agent_num,
                            item[0], item[1], item[2], item[3],
                            item[4], item[6], item[7], item[8], item[7] + item[8],
                        ])
                raw_file.flush()

        # Preserve the seven across-K pickle structures. The suffix prevents
        # overwriting receiver-only or earlier unidirectional results.
        for outcome in OUTCOME_NAMES:
            output_filename = (
                'visibility_extent_{0}_interval_{1}_{2}_across_K_size_{3}_bidirectional_1_whole_crowd'
                .format(visibility_extent, visibility_interval, outcome, agent_num)
            )
            with open(output_filename, 'wb') as out_file:
                pickle.dump(results_across_K[outcome], out_file)

    print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print('Visibility Extent, Interval {0}, bidirectional whole crowd: '.format(
        visibility_interval
    ), time.strftime('%H:%M:%S', time.gmtime(time.time() - t0)))


if __name__ == '__main__':
    main()
