// Numerical kernels for Visibility_extent_onset_selection_regression_full.py.
// A solution, a row dependency mask and a rank all require more than 32 bits.
#include <algorithm>
#include <bitset>
#include <cstdint>
#include <vector>

using Word = std::uint64_t;
using Index = std::int32_t;

struct Landscape {
    int n;
    const Word* masks;
    const Word* keys;

    // Address each NK table cell by its row and just the bits in that row.
    // SplitMix64 finalizer, high 53 bits as a uniform double in [0, 1).
    // The same cell always has the same value, even across crowd resets.
    static double contribution(Word state, Word mask, Word key) {
        Word x = key + (state & mask);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return double((x ^ (x >> 31)) >> 11) * 0x1.0p-53;
    }

    double fitness(Word state) const {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += contribution(state, masks[i], keys[i]);
        return sum / n;
    }
};

// Search and prioritization need only raw fitness. After the five crowds finish,
// scan *every* solution once to normalize outcomes and count strictly better
// solutions for all final best scores. No table or sort of 2^N scores.
extern "C" void scan(int n, const Word* masks, const Word* keys, Word begin, Word end,
                     int resets, const double* best, Word* higher, double* bounds) {
    constexpr int bits = 11;
    constexpr int block = 1 << bits;
    double scores[block], values[block];
    const double cutoff = resets ? *std::min_element(best, best + resets) : 1.0;
    for (Word start = begin; start < end;) {
        // A thread may start or end partway through an aligned block.
        int size = std::min<Word>(block - start % block, end - start);
        std::fill_n(scores, size, 0.0);
        for (int i = 0; i < n; ++i) {
            const unsigned mask = masks[i] & (block - 1);
            if (size == block && std::bitset<bits>(mask).count() <= bits - 2) {
                // High bits are constant. When each table entry is used at least
                // four times, compute it once per distinct subset of the low bits.
                const Word key = keys[i] + (start & masks[i]);
                unsigned offset = mask;
                do {
                    values[offset] = Landscape::contribution(offset, mask, key);
                    offset = (offset - 1) & mask;
                } while (offset != mask);
                for (int j = 0; j < block; ++j)
                    scores[j] += values[j & mask];
            } else {
                for (int j = 0; j < size; ++j)
                    scores[j] += Landscape::contribution(start + j, masks[i], keys[i]);
            }
        }
        start += size;
        for (int j = 0; j < size; ++j) {
            double score = scores[j] / n;
            bounds[0] = std::min(bounds[0], score);
            bounds[1] = std::max(bounds[1], score);
            if (score <= cutoff) continue;  // Cannot outrank any of the final solutions.
            for (int r = 0; r < resets; ++r) higher[r] += score > best[r];
        }
    }
}

struct Solver {
    Word state;
    double perceived;
    Word rejected;  // Previously rejected local moves from the current state.
};

struct Search {
    Landscape land;
    int breadth;
    const Index* domains;

    double perceived(Word state, int agent) const {
        double sum = 0;
        for (int j = 0; j < breadth; ++j) {
            int row = domains[agent * breadth + j];
            sum += land.contribution(state, land.masks[row], land.keys[row]);
        }
        return sum / breadth;
    }

    bool local(Solver& solver, int agent, Index choice) const {
        int bit = domains[agent * breadth + choice];
        Word flip = Word(1) << bit;
        if (solver.rejected & flip) return false;
        Word next = solver.state ^ flip;
        double score = perceived(next, agent);
        if (score > solver.perceived) {
            solver = {next, score, 0};
            return true;
        }
        solver.rejected |= flip;
        return false;
    }
};

// Python supplies independently shuffled contributor indices per receiver for
// random ordering, or a single shuffled order to break ties for soft ordering.
extern "C" int search(int n, int m, int breadth, int periods, int onset, int interval,
                      int visible, int soft, const Word* masks, const Word* keys,
                      const Index* domains, const Index* choices, Index* orders,
                      Word* states, Word* events, Index* counts, double* fitness) try {
    Search model{{n, masks, keys}, breadth, domains};
    std::vector<Solver> solvers(m);
    std::vector<Word> pool(m);
    std::vector<double> objective(m);
    for (int i = 0; i < m; ++i)
        solvers[i] = {states[i], model.perceived(states[i], i), 0};

    int adoptions = 0;
    for (int t = 1; t <= periods; ++t) {
        for (int i = 0; i < m; ++i)
            model.local(solvers[i], i, *choices++);
        if (!visible || t <= onset || (t - onset) % interval != 0) continue;

        // Use the same pre-adoption snapshot throughout this exchange.
        for (int i = 0; i < m; ++i) {
            pool[i] = solvers[i].state;
            objective[i] = model.land.fitness(pool[i]);
        }
        if (soft)
            std::stable_sort(orders, orders + visible, [&](Index a, Index b) {
                return objective[a] > objective[b];
            });
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < visible; ++j) {
                int peer = orders[j];
                if (peer == i || pool[peer] == solvers[i].state) continue;
                double score = model.perceived(pool[peer], i);
                if (score > solvers[i].perceived) {
                    solvers[i] = {pool[peer], score, 0};
                    events[2 * adoptions] = i;
                    events[2 * adoptions + 1] = pool[peer];
                    fitness[adoptions++] = objective[peer];
                    break;
                }
            }
            if (!soft) orders += visible;
        }
        if (soft) orders += visible;
        *counts++ = adoptions;
    }
    double best = 0;
    for (int i = 0; i < m; ++i) {
        states[i] = solvers[i].state;
        best = std::max(best, model.land.fitness(states[i]));
    }
    fitness[adoptions] = best;
    return 0;
} catch (...) {
    return -1;
}

// Same recipient, landscape and adopted state for every independent continuation.
// No later exposure. Include the starting fitness in the best attained fitness.
extern "C" double potential(int n, int breadth, int samples, int replications, int horizon,
                            const Word* masks, const Word* keys, const Index* domains,
                            const Word* events, const Index* choices) {
    Search model{{n, masks, keys}, breadth, domains};
    double total = 0;
    for (int i = 0; i < samples; ++i) {
        int agent = int(events[2 * i]);
        Word state = events[2 * i + 1];
        double initial = model.land.fitness(state);
        double perceived = model.perceived(state, agent);
        for (int r = 0; r < replications; ++r) {
            Solver solver{state, perceived, 0};
            double best = initial;
            for (int j = 0; j < horizon; ++j)
                if (model.local(solver, agent, *choices++))
                    best = std::max(best, model.land.fitness(solver.state));
            total += best - initial;
        }
    }
    return total / (samples * replications);
}
