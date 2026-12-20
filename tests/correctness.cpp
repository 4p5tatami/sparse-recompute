// Correctness tests. Run via `ctest --test-dir build --output-on-failure`.
//
// Invariant: after applying the same leaf updates, every algorithm produces a
// tree identical to set_leaf + rebuild_all, the oracle. Whole node arrays are
// compared, not just roots. Every algorithm test runs once per hash.
//
// On top of that, the account model: TransferLog::check accepts or rejects
// transfers correctly, points are conserved (the root's sum never changes), and a commit
// that fails is rolled back to exactly the previous tree.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "baselines/baselines.hpp"
#include "transfers.hpp"
#include "parallel_recompute.hpp"
#include "recompute.hpp"
#include "workload.hpp"

using namespace sr;

namespace {

int g_failures = 0;

// Unlike assert, CHECK reports the failing line and keeps going, so one run
// shows every failure instead of stopping at the first.
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,      \
                         __LINE__, #cond);                                   \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

constexpr std::uint64_t kBaseSeed = 0x5EED;

// Depth of leaf pos (root = 0). Leaves sit on at most two different depths.
template <NodeHasher H>
std::size_t leaf_depth(const NodeTree<H>& tree, std::size_t pos) {
    return static_cast<std::size_t>(std::bit_width(tree.leaf_node(pos))) - 1;
}

// Depth of the deepest leaf: ceil(log2 n).
std::size_t max_depth(std::size_t n) { return static_cast<std::size_t>(std::bit_width(n - 1)); }

template <NodeHasher H>
NodeTree<H> account_tree(std::size_t n, std::uint64_t seed) {
    return make_account_tree<H>(make_points(n, seed));
}

template <NodeHasher H>
NodeTree<H> oracle(NodeTree<H> tree, const std::vector<LeafUpdate>& updates) {
    for (const LeafUpdate& u : updates) {
        tree.set_leaf(u.account, tree.hasher().leaf(u.account, u.points));
    }
    tree.rebuild_all();
    return tree;
}

// Leaf updates straight from an RNG, not from TransferLog::check: accounts can
// repeat (check never repeats one) and k can exceed n.
std::vector<LeafUpdate> random_updates(std::size_t n, std::size_t k, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<LeafUpdate> updates(k);
    for (LeafUpdate& u : updates) {
        u.account = 1 + static_cast<std::size_t>(rng() % n);
        u.points = static_cast<Points>(rng() % 100'000);
    }
    return updates;
}

// ---- algorithms -------------------------------------------------------------

// Runs every algorithm on copies of `initial` and compares each against the
// oracle. Dedup algorithms must also agree on the amount of work.
template <NodeHasher H>
void check_algorithms(const NodeTree<H>& initial, const std::vector<LeafUpdate>& updates) {
    const NodeTree<H> expected = oracle(initial, updates);

    NodeTree<H> naive = initial;
    const RecomputeStats s_naive = recompute_naive(naive, updates);
    CHECK(naive == expected);
    std::size_t path_total = 0;  // naive recomputes every update's whole root path
    std::size_t longest_path = 0;
    for (const LeafUpdate& u : updates) {
        path_total += leaf_depth(initial, u.account);
        longest_path = std::max(longest_path, leaf_depth(initial, u.account));
    }
    CHECK(s_naive.nodes_recomputed == path_total);

    NodeTree<H> bottom_up = initial;
    const RecomputeStats s_bottom_up = recompute_bottom_up(bottom_up, updates);
    CHECK(bottom_up == expected);
    CHECK(s_bottom_up.nodes_recomputed <= s_naive.nodes_recomputed);
    CHECK(s_bottom_up.nodes_recomputed >= longest_path);  // at least one root path

    NodeTree<H> topdown = initial;
    const RecomputeStats s_topdown = recompute_topdown(topdown, updates);
    CHECK(topdown == expected);
    CHECK(s_topdown.nodes_recomputed == s_bottom_up.nodes_recomputed);

    // Parallel variants: same tree and same amount of work as top-down.
    const std::size_t work = s_topdown.nodes_recomputed;
    for (std::size_t threads : {1, 2, 4, 8}) {
        for (std::size_t grain : {1, 64}) {
            const ForkJoinConfig config{.max_threads = threads, .grain = grain};

            NodeTree<H> t = initial;
            CHECK(recompute_forkjoin_threads(t, updates, config).nodes_recomputed == work);
            CHECK(t == expected);

            NodeTree<H> o = initial;
            CHECK(recompute_forkjoin_omp(o, updates, config).nodes_recomputed == work);
            CHECK(o == expected);
        }
    }
    const std::size_t d_max = max_depth(initial.leaves());
    for (std::size_t threads : {1, 2, 4, 8}) {
        // d_max - 1 puts the cut between the two leaf depths when n is not a
        // power of two: some tasks are leaves, some are one-level subtrees.
        for (std::size_t depth : {std::size_t{0}, std::size_t{1}, std::size_t{3},
                                  d_max == 0 ? 0 : d_max - 1, d_max, d_max + 5}) {
            NodeTree<H> p = initial;
            const PartitionConfig config{.threads = threads, .partition_depth = depth};
            CHECK(recompute_partitioned(p, updates, config).nodes_recomputed == work);
            CHECK(p == expected);
        }
    }
}

template <NodeHasher H>
void test_random_updates() {
    std::uint64_t stream = 1;
    // Powers of two and uneven sizes (leaves on two depths).
    for (std::size_t n : {1, 2, 3, 4, 5, 7, 32, 100, 1000, 4096}) {
        const NodeTree<H> initial = account_tree<H>(n, derive_seed(kBaseSeed, 0));
        // 0, 1, small, and k > n (guarantees repeated accounts).
        for (std::size_t k : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{100},
                              2 * n + 3}) {
            check_algorithms(initial, random_updates(n, k, derive_seed(kBaseSeed, stream++)));
        }
    }
}

// The updates the benchmark actually uses: transfers through the transfer_log.
template <NodeHasher H>
void test_transfer_batches() {
    std::uint64_t stream = 1;
    for (std::size_t n : {2, 3, 100, 4096}) {
        const NodeTree<H> initial = account_tree<H>(n, derive_seed(kBaseSeed, 0));
        for (Distribution dist : {Distribution::Uniform, Distribution::Clustered}) {
            for (std::size_t k : {1, 50, 1000}) {
                const BatchSpec spec{.k = k, .dist = dist, .clusters = 3, .cluster_width = 64};
                TransferLog transfer_log;
                const CheckedBatch vb = transfer_log.check(
                    initial, make_batch(spec, n, derive_seed(kBaseSeed, stream++)));
                check_algorithms(initial, vb.updates);
            }
        }
    }
}

template <NodeHasher H>
void test_edge_cases() {
    const NodeTree<H> initial = account_tree<H>(64, kBaseSeed);
    const std::size_t last = initial.leaves();

    check_algorithms(initial, {{1, 100}, {last, 200}});  // first and last account
    check_algorithms(initial, {{4, 100}, {4, 200}});     // last update wins

    NodeTree<H> b = initial;
    recompute_topdown(b, std::vector<LeafUpdate>{{4, 100}, {4, 200}});
    CHECK(points_of(b, 4) == 200);

    // Single account: exactly one root path, log2(64) = 6 nodes.
    NodeTree<H> single = initial;
    CHECK(recompute_topdown(single, std::vector<LeafUpdate>{{6, 9}}).nodes_recomputed == 6);

    // Uneven tree (n = 5): accounts 1 and 2 are one level deeper than 3..5,
    // so a single update's path length depends on which account it is.
    const NodeTree<H> uneven = account_tree<H>(5, kBaseSeed);
    for (std::size_t pos = 1; pos <= 5; ++pos) {
        NodeTree<H> u = uneven;
        CHECK(recompute_topdown(u, std::vector<LeafUpdate>{{pos, 9}}).nodes_recomputed ==
              leaf_depth(uneven, pos));
    }
    check_algorithms(uneven, {{1, 1}, {5, 2}});
}

// Races tend to show up as rare, timing-dependent mismatches, so run the
// most fork-heavy configurations many times on large batches.
template <NodeHasher H>
void test_parallel_stress() {
    constexpr std::size_t n = 12'345;  // not a power of two: uneven subtrees
    const NodeTree<H> initial = account_tree<H>(n, derive_seed(kBaseSeed, 0));
    for (Distribution dist : {Distribution::Uniform, Distribution::Clustered}) {
        const BatchSpec spec{.k = 2000, .dist = dist, .clusters = 4, .cluster_width = 1024};
        TransferLog transfer_log;
        const std::vector<LeafUpdate> updates =
            transfer_log.check(initial, make_batch(spec, n, derive_seed(kBaseSeed, 999))).updates;
        const NodeTree<H> expected = oracle(initial, updates);
        const ForkJoinConfig fj{.max_threads = 8, .grain = 1};
        const PartitionConfig pc{.threads = 8, .partition_depth = 6};

        int mismatches = 0;
        for (int rep = 0; rep < 50; ++rep) {
            NodeTree<H> t = initial, o = initial, p = initial;
            recompute_forkjoin_threads(t, updates, fj);
            recompute_forkjoin_omp(o, updates, fj);
            recompute_partitioned(p, updates, pc);
            mismatches += !(t == expected) + !(o == expected) + !(p == expected);
        }
        CHECK(mismatches == 0);
    }
}

// ---- the sum tree ---------------------------------------------------------------

template <NodeHasher H>
void test_sum_tree() {
    const std::vector<Points> points = make_points(1000, kBaseSeed);
    const NodeTree<H> tree = make_account_tree<H>(points);
    const Points total = std::accumulate(points.begin(), points.end(), Points{0});
    CHECK(tree.root().sum == total);
    for (std::size_t account = 1; account <= tree.leaves(); ++account) {
        CHECK(points_of(tree, account) == points[account - 1]);
    }

    // The digest covers points: changing one account's points changes the root digest,
    // even when the total stays the same (moving 1 point between two accounts).
    NodeTree<H> moved = tree;
    recompute_topdown(moved, std::vector<LeafUpdate>{{1, points[0] + 1}, {2, points[1] - 1}});
    CHECK(moved.root().sum == total);
    CHECK(moved.root().digest != tree.root().digest);
}

// ---- checking transfers ---------------------------------------------------------------

template <NodeHasher H>
void test_transfers_by_hand() {
    const std::vector<Points> points = {100, 0, 50};
    const NodeTree<H> tree = make_account_tree<H>(points);
    TransferLog transfer_log;
    const std::vector<Transfer> transfers = {
        {1, 2, 60},  // ok:       40, 60, 50
        {1, 3, 50},  // rejected: account 1 has only 40 left
        {2, 3, 60},  // ok:       40,  0, 110 (spends points received earlier in the batch)
        {3, 1, 0},   // rejected: amounts must be positive
    };
    const CheckedBatch vb = transfer_log.check(tree, transfers);
    CHECK(vb.accepted == 2);
    CHECK(vb.rejected == 2);
    // Account 2 ends where it started, so it gets no update.
    CHECK(vb.updates.size() == 2);
    CHECK(vb.updates.size() == 2 && vb.updates[0].account == 1 && vb.updates[0].points == 40);
    CHECK(vb.updates.size() == 2 && vb.updates[1].account == 3 && vb.updates[1].points == 110);
    CHECK(points_of(tree, 1) == 100);  // check never touches the tree

    const auto& h = transfer_log.history();
    CHECK(h.size() == 4);
    CHECK(h.size() == 4 && h[0].status == TransferStatus::Accepted &&
          h[1].status == TransferStatus::NotEnoughPoints &&
          h[2].status == TransferStatus::Accepted &&
          h[3].status == TransferStatus::NotEnoughPoints);

    transfer_log.abandon_last_batch();
    CHECK(h.size() == 4 && h[0].status == TransferStatus::Abandoned &&
          h[1].status == TransferStatus::NotEnoughPoints);
}

// Many batches through check + commit, compared against a plain array of
// point counts updated transfer by transfer.
template <NodeHasher H>
void test_transfers_match_simulation() {
    constexpr std::size_t n = 500;
    std::vector<Points> expected = make_points(n, kBaseSeed);
    NodeTree<H> tree = make_account_tree<H>(expected);
    const Points total = tree.root().sum;
    TransferLog transfer_log;
    FaultInjector no_faults;

    for (std::uint64_t i = 0; i < 20; ++i) {
        const BatchSpec spec{.k = 300, .dist = i % 2 ? Distribution::Clustered
                                                     : Distribution::Uniform,
                             .max_amount = 50'000, .cluster_width = 50};
        const std::vector<Transfer> transfers = make_batch(spec, n, derive_seed(kBaseSeed, 1 + i));
        for (const Transfer& t : transfers) {
            if (expected[t.from - 1] >= t.amount) {
                expected[t.from - 1] -= t.amount;
                expected[t.to - 1] += t.amount;
            }
        }
        const CheckedBatch vb = transfer_log.check(tree, transfers);
        const CommitResult r = commit_batch(tree, vb.updates, recompute_topdown<H>, no_faults);
        CHECK(r.committed && r.attempts == 1 && r.rollbacks == 0);
        CHECK(tree.root().sum == total);  // transfers move points, never create them
    }
    bool all_match = true;
    for (std::size_t a = 1; a <= n; ++a) {
        all_match = all_match && points_of(tree, a) == expected[a - 1] && expected[a - 1] >= 0;
    }
    CHECK(all_match);
    CHECK(tree == make_account_tree<H>(expected));
}

// ---- commit, rollback, replay ---------------------------------------------------

template <NodeHasher H>
void test_commit_rollback() {
    constexpr std::size_t n = 1000;
    const NodeTree<H> initial = account_tree<H>(n, kBaseSeed);
    TransferLog transfer_log;
    const CheckedBatch vb =
        transfer_log.check(initial, make_batch({.k = 500}, n, derive_seed(kBaseSeed, 1)));
    const NodeTree<H> expected = oracle(initial, vb.updates);

    // Every attempt fails: the tree must be exactly the snapshot afterwards.
    {
        NodeTree<H> tree = initial;
        FaultInjector always(1.0, 7);
        const CommitResult r = commit_batch(tree, vb.updates, recompute_topdown<H>, always, 3);
        CHECK(!r.committed);
        CHECK(r.attempts == 3 && r.rollbacks == 3);
        CHECK(tree == initial);
    }

    // Faults half the time, with a parallel algorithm doing the applying: each
    // batch either commits (tree == oracle) or is rolled back (tree unchanged).
    {
        const ForkJoinConfig fj{.max_threads = 4, .grain = 16};
        auto parallel = [&](NodeTree<H>& t, std::span<const LeafUpdate> u) {
            return recompute_forkjoin_threads(t, u, fj);
        };
        std::size_t committed = 0;
        std::size_t replayed = 0;
        for (std::uint64_t seed = 0; seed < 40; ++seed) {
            NodeTree<H> tree = initial;
            FaultInjector half(0.5, seed);
            const CommitResult r = commit_batch(tree, vb.updates, parallel, half, 3);
            CHECK(r.committed ? tree == expected : tree == initial);
            CHECK(r.attempts == r.rollbacks + (r.committed ? 1 : 0));
            committed += r.committed;
            replayed += r.committed && r.rollbacks > 0;
        }
        // P(all 3 attempts fail) = 1/8, so over 40 seeds both outcomes, and
        // commits that needed a replay, should all show up.
        CHECK(committed > 0 && committed < 40);
        CHECK(replayed > 0);
    }

    // The undo log covers exactly the updated leaves and their ancestors.
    {
        UndoLog<H> undo;
        undo.record(initial, vb.updates);
        std::set<std::size_t> touched;
        for (const LeafUpdate& u : vb.updates) {
            for (std::size_t v = initial.leaf_node(u.account); v >= 1; v /= 2) touched.insert(v);
        }
        CHECK(undo.size() == touched.size());
    }
}

// ---- workload (independent of the hash) -----------------------------------------

void test_workload_determinism() {
    const std::uint64_t s = derive_seed(kBaseSeed, 0);
    CHECK(make_points(1000, s) == make_points(1000, s));
    CHECK(make_points(1000, s) != make_points(1000, s + 1));
    CHECK(derive_seed(kBaseSeed, 1) != derive_seed(kBaseSeed, 2));

    for (Distribution dist : {Distribution::Uniform, Distribution::Clustered}) {
        const BatchSpec spec{.k = 500, .dist = dist};
        const auto b1 = make_batch(spec, 65'536, s);
        const auto b2 = make_batch(spec, 65'536, s);
        const auto b3 = make_batch(spec, 65'536, s + 1);
        bool same = b1.size() == b2.size();
        bool differs = false;
        for (std::size_t i = 0; i < b1.size(); ++i) {
            same = same && b1[i].from == b2[i].from && b1[i].to == b2[i].to &&
                   b1[i].amount == b2[i].amount;
            differs = differs || b1[i].from != b3[i].from;
        }
        CHECK(same);
        CHECK(differs);
    }
}

void test_workload_ranges() {
    for (std::size_t n : {1, 2, 3, 32, 1000, 65'536}) {
        for (Points b : make_points(n, kBaseSeed)) CHECK(b >= 0 && b <= 100'000);
        for (Distribution dist : {Distribution::Uniform, Distribution::Clustered}) {
            const BatchSpec spec{.k = 1000, .dist = dist};
            const auto batch = make_batch(spec, n, kBaseSeed);
            CHECK(batch.size() == spec.k);
            bool ok = true;
            for (const Transfer& t : batch) {
                ok = ok && t.from >= 1 && t.from <= n && t.to >= 1 && t.to <= n;
                ok = ok && (n == 1 || t.from != t.to);
                ok = ok && t.amount >= 1 && t.amount <= spec.max_amount;
            }
            CHECK(ok);
        }
    }
}

// Clustered batches should touch far fewer 256-account ranges than uniform ones.
void test_clustered_is_clustered() {
    constexpr std::size_t n = 65'536;
    constexpr std::size_t width = 256;
    auto distinct_ranges = [](const std::vector<Transfer>& batch) {
        std::set<std::size_t> ranges;
        for (const Transfer& t : batch) {
            ranges.insert((t.from - 1) / width);
            ranges.insert((t.to - 1) / width);
        }
        return ranges.size();
    };

    const BatchSpec clustered{.k = 1000, .dist = Distribution::Clustered, .clusters = 4,
                              .cluster_width = 256};
    const BatchSpec uniform{.k = 1000, .dist = Distribution::Uniform};

    // Each 256-wide window straddles at most 2 ranges. The +1 nudge for a
    // transfer to itself can push one account into a third.
    CHECK(distinct_ranges(make_batch(clustered, n, kBaseSeed)) <= 3 * clustered.clusters);
    CHECK(distinct_ranges(make_batch(uniform, n, kBaseSeed)) > 200);
}

template <NodeHasher H>
void run_hash_tests() {
    test_random_updates<H>();
    test_transfer_batches<H>();
    test_edge_cases<H>();
    test_sum_tree<H>();
    test_transfers_by_hand<H>();
    test_transfers_match_simulation<H>();
    test_commit_rollback<H>();
    test_parallel_stress<H>();
}

} // namespace

int main() {
    test_workload_determinism();
    test_workload_ranges();
    test_clustered_is_clustered();
    run_hash_tests<Blake3Hash>();
    // run_hash_tests<Sha256Hash>();  // SHA-256 disabled: see hashes.hpp

    if (g_failures == 0) {
        std::printf("all correctness tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
}
