// Benchmark harness.
//
// Method:
//   - Each configuration (tree size, k, distribution) starts from the same
//     accounts: make_points + make_account_tree, outside the timed region.
//   - Batches of k transfers are checked once, up front: TransferLog::check
//     runs them in order against the evolving point counts, and its leaf
//     updates are stored. Its time is reported as its own row ("check").
//   - Every algorithm then replays the identical sequence of stored update
//     lists, starting from the identical tree, one batch after another (no
//     reset), so the tree evolves as it would in a real system.
//   - Each configuration runs `warmup` untimed batches, then `trials` timed
//     ones. Summaries report the median (robust to OS noise).
//   - Timed region = the full algorithm call: apply leaves (one leaf hash per
//     update) + sort + recompute (+ thread creation / scheduling for parallel
//     variants). The "prep" row times only apply + sort: the sequential part
//     every algorithm shares.
//   - After each configuration the final root (digest and sum) is compared
//     against the state the check pass produced: a benchmark of a wrong answer
//     is worthless.
//   - Commit faults are off here: rollback and replay are exercised by the
//     tests, and would only add noise to algorithm timings.
//
// Modes:
//   benchmark            full sweep over sizes, k, threads, grain, depth
//   benchmark --quick    tiny sweep for a sanity check
//   --out PATH           CSV path (default results/timings.csv)

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "baselines/baselines.hpp"
#include "hashes.hpp"
#include "transfers.hpp"
#include "parallel_recompute.hpp"
#include "recompute.hpp"
#include "workload.hpp"

using namespace sr;

namespace {

constexpr std::uint64_t kBaseSeed = 0xB5EED;

template <NodeHasher H>
using RunFn = std::function<RecomputeStats(NodeTree<H>&, std::span<const LeafUpdate>)>;

template <NodeHasher H>
struct Algorithm {
    std::string name;
    std::size_t threads = 1;
    std::size_t grain = 0;  // 0 = not applicable
    std::size_t depth = 0;  // 0 = not applicable
    RunFn<H> run;
    bool produces_tree = true;  // false for "prep" (leaves only, no recompute)
    bool parallel = false;
};

struct Sweep {
    std::vector<std::size_t> log_ns;
    std::vector<std::size_t> ks;
    bool include_naive;
    std::vector<std::size_t> fj_threads;           // fork-join (both variants)
    std::vector<std::size_t> fj_grains;
    std::vector<std::size_t> fj_threads_only_omp;  // extra P values for OpenMP only
    std::vector<std::size_t> part_threads;
    std::vector<std::size_t> part_depths;
    std::size_t warmup;
    std::size_t trials;
};

Sweep full_sweep() {
    return {.log_ns = {16, 20},
            .ks = {500, 1000, 10000},
            .include_naive = true,
            .fj_threads = {1, 2, 4, 6, 8, 14, 20},
            .fj_grains = {16, 128},
            .fj_threads_only_omp = {},
            .part_threads = {1, 2, 4, 6, 8, 14, 20},
            .part_depths = {3, 6},
            .warmup = 5,
            .trials = 31};
}

Sweep quick_sweep() {
    return {.log_ns = {16},
            .ks = {1000},
            .include_naive = true,
            .fj_threads = {1, 4},
            .fj_grains = {64},
            .fj_threads_only_omp = {},
            .part_threads = {1, 4},
            .part_depths = {4},
            .warmup = 2,
            .trials = 5};
}

const char* to_string(Distribution d) {
    return d == Distribution::Uniform ? "uniform" : "clustered";
}

template <NodeHasher H>
std::vector<Algorithm<H>> make_algorithms(const Sweep& sweep) {
    std::vector<Algorithm<H>> algos;
    // topdown first: it is the self-relative baseline.
    algos.push_back({.name = "topdown", .run = recompute_topdown<H>});
    algos.push_back({.name = "prep", .run = [](NodeTree<H>& t, std::span<const LeafUpdate> b) {
                         apply_leaf_updates(t, b);
                         const auto idx = sorted_leaf_positions(b);
                         // Observable side effect so the sort cannot be optimized away.
                         static volatile std::size_t sink;
                         sink = idx.empty() ? 0 : idx.back();
                         return RecomputeStats{};
                     },
                     .produces_tree = false});
    if (sweep.include_naive) algos.push_back({.name = "naive", .run = recompute_naive<H>});
    algos.push_back({.name = "bottom_up", .run = recompute_bottom_up<H>});

    auto add_forkjoin = [&](std::size_t p, std::size_t g, bool threads_too) {
        const ForkJoinConfig fj{.max_threads = p, .grain = g};
        if (threads_too) {
            algos.push_back({.name = "forkjoin_threads", .threads = p, .grain = g,
                             .run = [fj](NodeTree<H>& t, std::span<const LeafUpdate> b) {
                                 return recompute_forkjoin_threads(t, b, fj);
                             },
                             .parallel = true});
        }
        algos.push_back({.name = "forkjoin_omp", .threads = p, .grain = g,
                         .run = [fj](NodeTree<H>& t, std::span<const LeafUpdate> b) {
                             return recompute_forkjoin_omp(t, b, fj);
                         },
                         .parallel = true});
    };
    for (std::size_t p : sweep.fj_threads)
        for (std::size_t g : sweep.fj_grains) add_forkjoin(p, g, true);
    for (std::size_t p : sweep.fj_threads_only_omp)
        for (std::size_t g : sweep.fj_grains) add_forkjoin(p, g, false);

    for (std::size_t p : sweep.part_threads) {
        for (std::size_t d : sweep.part_depths) {
            const PartitionConfig pc{.threads = p, .partition_depth = d};
            algos.push_back({.name = "partitioned", .threads = p, .depth = d,
                             .run = [pc](NodeTree<H>& t, std::span<const LeafUpdate> b) {
                                 return recompute_partitioned(t, b, pc);
                             },
                             .parallel = true});
        }
    }
    return algos;
}

template <NodeHasher H>
std::string label(const Algorithm<H>& a) {
    std::string s = a.name;
    if (a.name.starts_with("forkjoin")) {
        s += " P=" + std::to_string(a.threads) + " g=" + std::to_string(a.grain);
    } else if (a.name == "partitioned") {
        s += " P=" + std::to_string(a.threads) + " d=" + std::to_string(a.depth);
    }
    return s;
}

std::int64_t median(std::vector<std::int64_t> v) {
    if (v.empty()) return 0;
    std::ranges::sort(v);
    return v[v.size() / 2];
}

std::int64_t elapsed_ns(std::chrono::steady_clock::time_point t0,
                        std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
}

// Latency of one internal-node hash, measured as a dependent chain (each call
// needs the previous result), in nanoseconds.
template <NodeHasher H>
double measure_ns_per_hash() {
    constexpr std::uint64_t kCalls = 200'000;
    const H h{};
    Node x = h.leaf(1, 0);
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint64_t i = 0; i < kCalls; ++i) x = h(x, x);
    const auto t1 = std::chrono::steady_clock::now();
    static volatile std::uint8_t sink;
    sink = x.digest[0];
    return static_cast<double>(elapsed_ns(t0, t1)) / kCalls;
}

// One line of the summary table.
struct GroupResult {
    std::size_t log_n;
    std::size_t k;
    Distribution dist;
    double updates_per_batch;  // distinct accounts changed, on average
    double rejected_pct;       // transfers rejected: source had too few points
    std::int64_t check;        // TransferLog::check, per batch
    std::int64_t topdown;
    std::int64_t bottom_up;
    std::int64_t prep;
    std::int64_t best_parallel;
    std::string best_parallel_label;
};

// The whole sweep for one hash. A template so a second hash could be added
// with one more call in main.
template <NodeHasher H>
void run_hash(const char* hash_name, const Sweep& sweep, std::ofstream& csv,
              std::vector<GroupResult>& results, int& wrong_results) {
    const double ns_per_hash = measure_ns_per_hash<H>();
    const std::vector<Algorithm<H>> algos = make_algorithms<H>(sweep);
    const std::size_t batches = sweep.warmup + sweep.trials;

    for (std::size_t log_n : sweep.log_ns) {
        // Sizes stay powers of two so results compare with earlier runs.
        const std::size_t n = std::size_t{1} << log_n;
        const NodeTree<H> initial =
            make_account_tree<H>(make_points(n, derive_seed(kBaseSeed, 0)));

        for (std::size_t k : sweep.ks) {
            for (Distribution dist : {Distribution::Uniform, Distribution::Clustered}) {
                const BatchSpec spec{.k = k, .dist = dist, .clusters = 4, .cluster_width = 4096};

                // Check pass: run every batch through TransferLog::check in
                // order and keep its updates. `expected` follows along, so it ends in the state
                // every algorithm must reach.
                NodeTree<H> expected = initial;
                TransferLog transfer_log;
                std::vector<std::vector<LeafUpdate>> updates(batches);
                std::vector<std::int64_t> check_times;
                std::size_t total_updates = 0;
                std::size_t rejected = 0;
                for (std::size_t i = 0; i < batches; ++i) {
                    const std::vector<Transfer> transfers =
                        make_batch(spec, n, derive_seed(kBaseSeed, 1 + i));
                    const auto t0 = std::chrono::steady_clock::now();
                    CheckedBatch vb = transfer_log.check(expected, transfers);
                    const auto t1 = std::chrono::steady_clock::now();
                    recompute_topdown(expected, vb.updates);
                    if (i >= sweep.warmup) {
                        check_times.push_back(elapsed_ns(t0, t1));
                        total_updates += vb.updates.size();
                        rejected += vb.rejected;
                    }
                    updates[i] = std::move(vb.updates);
                }

                GroupResult group{
                    .log_n = log_n, .k = k, .dist = dist,
                    .updates_per_batch = static_cast<double>(total_updates) / sweep.trials,
                    .rejected_pct = 100.0 * static_cast<double>(rejected) /
                                    static_cast<double>(k * sweep.trials),
                    .check = median(check_times)};

                std::printf("\n== %s  log_n=%zu  k=%zu  %s  (%.1f ns/hash, %.0f updates/batch, "
                            "%.1f%% rejected) ==\n",
                            hash_name, log_n, k, to_string(dist), ns_per_hash,
                            group.updates_per_batch, group.rejected_pct);
                std::printf("  %-34s %10s %8s %11s %12s\n", "algorithm", "median_us", "nodes",
                            "vs_topdown", "vs_best_seq");
                std::printf("  %-34s %10.1f\n", "check transfers", group.check / 1e3);

                std::int64_t best_seq = 0;  // fastest of topdown and bottom_up

                for (const Algorithm<H>& algo : algos) {
                    NodeTree<H> tree = initial;
                    std::vector<std::int64_t> times;
                    std::size_t nodes = 0;

                    for (std::size_t i = 0; i < batches; ++i) {
                        const auto t0 = std::chrono::steady_clock::now();
                        const RecomputeStats stats = algo.run(tree, updates[i]);
                        const auto t1 = std::chrono::steady_clock::now();
                        if (i < sweep.warmup) continue;

                        const std::int64_t ns = elapsed_ns(t0, t1);
                        times.push_back(ns);
                        nodes = stats.nodes_recomputed;
                        csv << algo.name << ',' << log_n << ',' << k << ',' << to_string(dist)
                            << ',' << algo.threads << ',' << algo.grain << ',' << algo.depth
                            << ',' << hash_name << ',' << ns_per_hash << ','
                            << (i - sweep.warmup) << ',' << ns << ',' << stats.nodes_recomputed
                            << ',' << updates[i].size() << ',' << kBaseSeed << '\n';
                    }

                    if (algo.produces_tree && !(tree.root() == expected.root())) {
                        std::fprintf(stderr, "WRONG RESULT: %s\n", label(algo).c_str());
                        ++wrong_results;
                    }

                    const std::int64_t med = median(times);
                    if (algo.name == "topdown") group.topdown = best_seq = med;
                    if (algo.name == "bottom_up") {
                        group.bottom_up = med;
                        best_seq = std::min(best_seq, med);
                    }
                    if (algo.name == "prep") group.prep = med;
                    if (algo.parallel &&
                        (group.best_parallel == 0 || med < group.best_parallel)) {
                        group.best_parallel = med;
                        group.best_parallel_label = label(algo);
                    }
                    std::printf("  %-34s %10.1f %8zu %10.2fx %11.2fx\n", label(algo).c_str(),
                                med / 1e3, nodes, static_cast<double>(group.topdown) / med,
                                static_cast<double>(best_seq) / med);
                }
                results.push_back(group);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool quick = false;
    std::string out_path = "results/timings.csv";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") {
            quick = true;
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            std::fprintf(stderr, "usage: benchmark [--quick] [--out PATH]\n");
            return 2;
        }
    }
    const Sweep sweep = quick ? quick_sweep() : full_sweep();

    std::ofstream csv(out_path);
    if (!csv) {
        std::fprintf(stderr, "cannot open %s (run from the project root?)\n", out_path.c_str());
        return 1;
    }
    csv << "algorithm,log_n,k,distribution,threads,grain,partition_depth,hash,"
           "ns_per_hash,trial,ns,nodes_recomputed,leaf_updates,seed\n";

    std::printf("hardware threads: %u, seed: 0x%llx, warmup %zu, trials %zu\n",
                std::thread::hardware_concurrency(),
                static_cast<unsigned long long>(kBaseSeed), sweep.warmup, sweep.trials);

    // Global warm-up: keep the CPU busy for ~1 s so clocks have ramped up
    // before the first measured configuration (otherwise whichever algorithm
    // runs first is penalized).
    {
        constexpr std::size_t n = std::size_t{1} << 16;
        Blake3Tree warm = make_account_tree<Blake3Hash>(make_points(n, kBaseSeed));
        TransferLog transfer_log;
        const auto updates =
            transfer_log.check(warm, make_batch({.k = 1000}, n, kBaseSeed)).updates;
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (std::chrono::steady_clock::now() < until) recompute_topdown(warm, updates);
    }

    int wrong_results = 0;
    std::vector<GroupResult> results;
    run_hash<Blake3Hash>("blake3", sweep, csv, results, wrong_results);

    // Compact table: one line per (size, k, distribution).
    //   self_rel = topdown / best parallel   (same algorithm, 1 vs P threads)
    //   absolute = best sequential / best parallel
    std::printf("\n== summary (medians in us) ==\n");
    std::printf("%5s %6s %10s %8s %7s %8s %9s %9s %7s  %-28s %9s %9s %9s\n", "log_n", "k",
                "dist", "updates", "rej%", "check", "topdown", "bottomup", "prep",
                "best parallel", "par_us", "self_rel", "absolute");
    for (const GroupResult& g : results) {
        const std::int64_t best_seq = std::min(g.topdown, g.bottom_up);
        std::printf("%5zu %6zu %10s %8.0f %6.1f%% %8.0f %9.0f %9.0f %7.0f  %-28s %9.0f %8.2fx "
                    "%8.2fx\n",
                    g.log_n, g.k, to_string(g.dist), g.updates_per_batch, g.rejected_pct,
                    g.check / 1e3, g.topdown / 1e3, g.bottom_up / 1e3, g.prep / 1e3,
                    g.best_parallel_label.c_str(), g.best_parallel / 1e3,
                    static_cast<double>(g.topdown) / g.best_parallel,
                    static_cast<double>(best_seq) / g.best_parallel);
    }

    std::printf("\nwrote %s\n", out_path.c_str());
    if (wrong_results) {
        std::fprintf(stderr, "%d configuration(s) produced a wrong root\n", wrong_results);
        return 1;
    }
    return 0;
}
