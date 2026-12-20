#pragma once
// Accounts, transfers of points, and committing a batch of transfers to the tree.
//
// Model: leaf pos is account pos (ids 1..n, per tree) and holds that account's
// points. A batch is processed in two phases:
//   1. TransferLog::check runs the transfers one by one, in order, against
//      running point counts kept in memory (an unordered_map overlay on top of
//      the counts committed in the tree). A transfer from an account without
//      enough points is rejected; the rest of the batch carries on. The tree
//      is not touched. The output is the final point count of every account
//      the batch changed: one LeafUpdate per account.
//   2. commit_batch applies those updates to the tree with any recompute
//      algorithm. Before it writes anything it records an undo log (the old
//      value of every node the batch can write). If the apply fails partway,
//      the log restores the tree to that snapshot and the batch is replayed.
//      Failures are injected (FaultInjector) to stand in for infrastructure
//      faults: a crashed worker, a lost write.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "aggregator.hpp"
#include "hashes.hpp"
#include "recompute.hpp"

namespace sr {

// Move `amount` points (> 0) from account `from` to account `to`, both in [1, n].
struct Transfer {
    std::size_t from;
    std::size_t to;
    Points amount;
};

// Builds the tree from the accounts' starting points: account i (1-indexed)
// gets points[i - 1]. The hash is not deducible from the arguments, so name
// it: make_account_tree<Blake3Hash>(points). Instantiated in transfers.cpp.
template <NodeHasher H>
NodeTree<H> make_account_tree(std::span<const Points> points);

// Points of `account` as committed in the tree (its leaf's sum).
template <NodeHasher H>
Points points_of(const NodeTree<H>& tree, std::size_t account) {
    return tree.node(tree.leaf_node(account)).sum;
}

// ---- phase 1: checking transfers ----------------------------------------------

enum class TransferStatus {
    Accepted,         // passed the check; takes effect once its batch commits
    NotEnoughPoints,  // rejected: the source had too few points at that point
    Abandoned,        // passed the check, but its batch never committed
};

struct TransferRecord {
    std::size_t batch;  // which check() call it came from, counting from 0
    Transfer transfer;
    TransferStatus status;
};

// What check() hands to the commit phase.
struct CheckedBatch {
    std::vector<LeafUpdate> updates;  // one per changed account, sorted by account
    std::size_t accepted = 0;
    std::size_t rejected = 0;
};

class TransferLog {
public:
    // Phase 1 for one batch: runs `transfers` in order against the points
    // committed in `tree` plus the batch's own earlier transfers, and appends
    // every transfer to the history with its status. Does not modify the tree.
    // Instantiated in transfers.cpp.
    template <NodeHasher H>
    CheckedBatch check(const NodeTree<H>& tree, std::span<const Transfer> transfers);

    // Call when the most recent batch could not be committed: its accepted
    // transfers become Abandoned, so the history matches the tree again.
    void abandon_last_batch();

    [[nodiscard]] const std::vector<TransferRecord>& history() const { return history_; }

private:
    std::vector<TransferRecord> history_;
    std::size_t batches_ = 0;
    std::size_t last_batch_begin_ = 0;  // index in history_ of the last batch's first entry
    // Running points of the accounts the current batch has touched. A member
    // so its buckets are reused from batch to batch; cleared at the start of each.
    std::unordered_map<std::size_t, Points> pending_;
};

// ---- phase 2: commit with rollback --------------------------------------------

// Decides, attempt by attempt, whether applying a batch fails and how far it
// gets first. Seeded, so a run with faults is reproducible.
class FaultInjector {
public:
    explicit FaultInjector(double probability = 0.0, std::uint64_t seed = 0)
        : probability_(probability), rng_(seed) {}

    // nullopt: this attempt succeeds. Otherwise the number of updates that get
    // applied (leaves and their ancestors) before the failure, in
    // [0, batch_size): the failure always leaves the batch half done.
    std::optional<std::size_t> next(std::size_t batch_size) {
        if (probability_ <= 0.0) return std::nullopt;
        // Top 53 bits as a double in [0, 1), the way std::generate_canonical
        // does it, but with a result that is the same on every standard library.
        const double u = static_cast<double>(rng_() >> 11) * 0x1.0p-53;
        if (u >= probability_) return std::nullopt;
        return batch_size == 0 ? 0 : static_cast<std::size_t>(rng_() % batch_size);
    }

private:
    double probability_;
    std::mt19937_64 rng_;
};

// The snapshot: the old value of every node a batch can write, which is its
// updated leaves and all of their ancestors, each saved once. Restoring it
// returns the tree to exactly the state before the batch, whatever subset of
// those nodes was written. Costs O(nodes the batch touches), not O(n).
template <NodeHasher H>
class UndoLog {
public:
    void record(const NodeTree<H>& tree, std::span<const LeafUpdate> updates) {
        saved_.clear();
        seen_.clear();
        for (const LeafUpdate& u : updates) {
            // Walk up until the root, or until a node already saved: then all
            // of its ancestors are saved too.
            for (std::size_t v = tree.leaf_node(u.account); v >= 1; v /= 2) {
                if (!seen_.insert(v).second) break;
                saved_.emplace_back(v, tree.node(v));
            }
        }
    }

    void restore(NodeTree<H>& tree) const {
        for (const auto& [v, old] : saved_) tree.node(v) = old;
    }

    [[nodiscard]] std::size_t size() const { return saved_.size(); }

private:
    std::vector<std::pair<std::size_t, Node>> saved_;  // (heap index, old value)
    std::unordered_set<std::size_t> seen_;
};

struct CommitResult {
    bool committed = false;     // false: every attempt failed; tree left at the snapshot
    std::size_t attempts = 0;   // including the one that succeeded
    std::size_t rollbacks = 0;  // attempts that failed and were undone
    RecomputeStats stats;       // of the successful attempt
};

// Phase 2: apply `updates` to the tree with `recompute` (any algorithm with the
// recompute contract, e.g. recompute_topdown<H> or a lambda around a parallel
// variant). On an injected failure, roll back to the snapshot and replay, up
// to max_attempts times in all.
//
// A template over the callable, so it lives in the header: it can't be
// compiled ahead of time for every lambda a caller might pass.
template <NodeHasher H, typename Recompute>
CommitResult commit_batch(NodeTree<H>& tree, std::span<const LeafUpdate> updates,
                          Recompute&& recompute, FaultInjector& faults,
                          std::size_t max_attempts = 3) {
    UndoLog<H> undo;
    undo.record(tree, updates);

    CommitResult result;
    while (result.attempts < max_attempts) {
        ++result.attempts;
        if (const std::optional<std::size_t> applied = faults.next(updates.size())) {
            // Simulated fault: the first *applied updates went in (leaves and
            // ancestors), then the apply died. Undo everything.
            recompute(tree, updates.first(*applied));
            undo.restore(tree);
            ++result.rollbacks;
            continue;  // replay the whole batch
        }
        result.stats = recompute(tree, updates);
        result.committed = true;
        return result;
    }
    return result;
}

} // namespace sr
