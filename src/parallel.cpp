#include "parallel_recompute.hpp"
#include "detail/subtree.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <span>
#include <thread>
#include <vector>

// Parallel variants. Declarations, configs and the no-locks argument are in
// parallel_recompute.hpp. All three reuse detail::recompute_subtree (the
// sequential top-down) for every piece of work that is not split further.

namespace sr {

namespace {

// Where a node's children split its slice of affected leaf positions.
struct Split {
    std::size_t tm;                     // left child covers [tl, tm]
    std::span<const std::size_t> left;  // affected positions <= tm
    std::span<const std::size_t> right; // affected positions >  tm
};

Split split_at_mid(std::span<const std::size_t> affected, std::size_t tl, std::size_t tr) {
    const std::size_t tm = tl + (tr - tl) / 2;
    const auto at = static_cast<std::size_t>(
        std::ranges::upper_bound(affected, tm) - affected.begin());
    return {tm, affected.first(at), affected.subspan(at)};
}

// ---- C2-threads -------------------------------------------------------------

// `budget` = how many *additional* threads this call may have running at once.
template <NodeHasher H>
std::size_t forkjoin_threads(NodeTree<H>& tree, std::size_t node,
                             std::span<const std::size_t> affected,
                             std::size_t tl, std::size_t tr,
                             std::size_t budget, std::size_t grain) {
    if (tl == tr || affected.empty()) return 0;
    if (budget == 0) {
        return detail::recompute_subtree(tree, node, affected, tl, tr);
    }

    const Split s = split_at_mid(affected, tl, tr);
    std::size_t left_count = 0;
    std::size_t right_count = 0;

    if (s.left.empty() || s.right.empty() || std::min(s.left.size(), s.right.size()) < grain) {
        // No fork here. The two calls run one after the other, never at the
        // same time, so each may use the whole budget further down.
        left_count = forkjoin_threads(tree, 2 * node, s.left, tl, s.tm, budget, grain);
        right_count = forkjoin_threads(tree, 2 * node + 1, s.right, s.tm + 1, tr, budget, grain);
    } else {
        // Fork: one new thread takes the left child. Split what is left of
        // the budget in proportion to the work on each side, rounded to the
        // nearest thread. (Plain integer division rounded down: with 2 threads
        // left and 49.9% of the work on the left, the left side got 0 and ran
        // single-threaded while the right got both, so P=4 ran like P=2.)
        const std::size_t remaining = budget - 1;
        const std::size_t total = affected.size();
        const std::size_t left_budget = (remaining * s.left.size() + total / 2) / total;
        const std::size_t right_budget = remaining - left_budget;

        {
            // jthread joins in its destructor, so leaving this block is the
            // join, even if the right-hand recursion throws (a plain
            // std::thread would call std::terminate instead).
            std::jthread left_worker([&] {
                left_count = forkjoin_threads(tree, 2 * node, s.left, tl, s.tm, left_budget, grain);
            });
            right_count = forkjoin_threads(tree, 2 * node + 1, s.right, s.tm + 1, tr,
                                           right_budget, grain);
        }  // join: left_count and the left subtree's nodes are now visible here
    }

    tree.recompute_node(node);
    return left_count + right_count + 1;
}

// ---- C2-omp -----------------------------------------------------------------

template <NodeHasher H>
std::size_t forkjoin_omp(NodeTree<H>& tree, std::size_t node,
                         std::span<const std::size_t> affected,
                         std::size_t tl, std::size_t tr, std::size_t grain) {
    if (tl == tr || affected.empty()) return 0;
    if (affected.size() < grain) {
        // Too little work to be worth any more tasks below this point.
        return detail::recompute_subtree(tree, node, affected, tl, tr);
    }

    const Split s = split_at_mid(affected, tl, tr);
    std::size_t left_count = 0;
    std::size_t right_count = 0;

    // The left child becomes a task that any idle thread in the team may run.
    // Data-sharing is spelled out (default(none)) rather than left implicit:
    // `tree` and `left_count` must be shared (the task writes through them);
    // everything else is copied into the task when it is created.
    // if(...) runs the task immediately in this thread when it is too small.
#pragma omp task default(none) shared(tree, left_count) \
    firstprivate(node, s, tl, grain) if (s.left.size() >= grain)
    left_count = forkjoin_omp(tree, 2 * node, s.left, tl, s.tm, grain);

    right_count = forkjoin_omp(tree, 2 * node + 1, s.right, s.tm + 1, tr, grain);

#pragma omp taskwait  // wait for the left task: the join
    tree.recompute_node(node);
    return left_count + right_count + 1;
}

// ---- C1 ---------------------------------------------------------------------

// One task: an affected subtree whose root is at the partition depth (or a
// leaf above it, when that branch of the tree is shallower).
struct Task {
    std::size_t root;
    std::span<const std::size_t> slice;  // affected positions in [tl, tr]
    std::size_t tl, tr;
};

// Walks down from `node`, splitting `affected` like the top-down descent, and
// emits one task per affected node `depth` levels below (or per affected leaf
// reached first). Emitted left to right, so tasks are in leaf order.
void collect_tasks(std::size_t node, std::span<const std::size_t> affected,
                   std::size_t tl, std::size_t tr, std::size_t depth,
                   std::vector<Task>& tasks) {
    if (affected.empty()) return;
    if (depth == 0 || tl == tr) {
        tasks.push_back({node, affected, tl, tr});
        return;
    }
    const Split s = split_at_mid(affected, tl, tr);
    collect_tasks(2 * node, s.left, tl, s.tm, depth - 1, tasks);
    collect_tasks(2 * node + 1, s.right, s.tm + 1, tr, depth - 1, tasks);
}

} // namespace

template <NodeHasher H>
RecomputeStats recompute_forkjoin_threads(NodeTree<H>& tree, std::span<const LeafUpdate> batch,
                                          const ForkJoinConfig& config) {
    apply_leaf_updates(tree, batch);
    const std::vector<std::size_t> affected = sorted_leaf_positions(batch);

    const std::size_t budget = std::max<std::size_t>(config.max_threads, 1) - 1;
    const std::size_t grain = std::max<std::size_t>(config.grain, 1);
    return {forkjoin_threads(tree, 1, affected, 1, tree.leaves(), budget, grain)};
}

template <NodeHasher H>
RecomputeStats recompute_forkjoin_omp(NodeTree<H>& tree, std::span<const LeafUpdate> batch,
                                      const ForkJoinConfig& config) {
    apply_leaf_updates(tree, batch);
    const std::vector<std::size_t> affected = sorted_leaf_positions(batch);

    const std::size_t leaf_count = tree.leaves();
    const int threads = static_cast<int>(std::max<std::size_t>(config.max_threads, 1));
    const std::size_t grain = std::max<std::size_t>(config.grain, 1);

    std::size_t recomputed = 0;
    // Start a team of `threads` threads; exactly one of them (single) runs the
    // root call, and the others pick up tasks as they are created. The
    // implicit barrier at the end of the region waits for all tasks.
#pragma omp parallel num_threads(threads) default(none) \
    shared(tree, affected, recomputed, leaf_count, grain)
#pragma omp single
    recomputed = forkjoin_omp(tree, 1, affected, 1, leaf_count, grain);

    return {recomputed};
}

template <NodeHasher H>
RecomputeStats recompute_partitioned(NodeTree<H>& tree, std::span<const LeafUpdate> batch,
                                     const PartitionConfig& config) {
    apply_leaf_updates(tree, batch);
    const std::vector<std::size_t> affected = sorted_leaf_positions(batch);

    const std::size_t leaf_count = tree.leaves();
    const std::size_t depth = config.partition_depth;

    // Leaves no longer sit at one depth, so a leaf's depth-d ancestor can't be
    // found with a shift: walk down once, the same way the descent splits.
    std::vector<Task> tasks;
    collect_tasks(1, affected, 1, leaf_count, depth, tasks);

    const std::size_t threads = std::max<std::size_t>(config.threads, 1);
    std::vector<std::size_t> per_worker(threads, 0);
    std::atomic<std::size_t> next_task{0};

    // Each worker repeatedly claims the next unclaimed task. fetch_add hands
    // out every index exactly once; memory_order_relaxed is enough because
    // the counter only needs to be unique (the tasks themselves were fully
    // built before the threads started).
    auto worker = [&](std::size_t id) {
        std::size_t local = 0;  // counted locally, written once: no contention
        for (std::size_t t; (t = next_task.fetch_add(1, std::memory_order_relaxed)) < tasks.size();) {
            const Task& task = tasks[t];
            local += detail::recompute_subtree(tree, task.root, task.slice, task.tl, task.tr);
        }
        per_worker[id] = local;
    };

    {
        std::vector<std::jthread> helpers;
        helpers.reserve(threads - 1);
        for (std::size_t id = 1; id < threads; ++id) helpers.emplace_back(worker, id);
        worker(0);  // the calling thread works too instead of idling
    }  // barrier: every jthread joins here

    // Top merge: the same descent from the root, cut off at the partition
    // depth, where the tasks' roots are now final. Branches that reach a leaf
    // before that depth stop at the leaf as usual.
    std::size_t recomputed = detail::recompute_subtree(tree, 1, affected, 1, leaf_count, depth);

    for (const std::size_t count : per_worker) recomputed += count;
    return {recomputed};
}

// ---- explicit instantiation: one copy of each variant per hash -------------

template RecomputeStats recompute_forkjoin_threads(Blake3Tree&, std::span<const LeafUpdate>,
                                                   const ForkJoinConfig&);

template RecomputeStats recompute_forkjoin_omp(Blake3Tree&, std::span<const LeafUpdate>,
                                               const ForkJoinConfig&);

template RecomputeStats recompute_partitioned(Blake3Tree&, std::span<const LeafUpdate>,
                                              const PartitionConfig&);

} // namespace sr
