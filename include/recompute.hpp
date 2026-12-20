#pragma once
// Batch representation, shared contract, and the sequential top-down algorithm.
//
// Contract shared by every recompute algorithm (sequential and parallel):
//   - Applies every update in `batch` to the leaves, then recomputes all
//     affected ancestors so the tree is fully consistent on return.
//   - The batch arrives in arbitrary (chronological) order; algorithms must
//     not assume it is sorted, and must not modify it.
//   - If a leaf appears more than once, the last update in batch order wins.
//   - Afterwards the tree must equal a tree with the same leaves built via
//     rebuild_all(). That is what the correctness tests check.
//   - Every affected internal node is recomputed exactly once, so
//     nodes_recomputed is the same for all dedup algorithms on the same batch.
//
// Every algorithm is a template over the hash H, deduced from the tree passed
// in. The bodies stay in the .cpp files, which compile them for each hash in
// hashes.hpp (explicit instantiation); a tree with any other H won't link.

#include <cstddef>
#include <span>
#include <vector>

#include "aggregator.hpp"
#include "hashes.hpp"

namespace sr {

// The new point count of one account. The account id is its leaf position, in
// [1, n]. The transfer_log (transfers.hpp) produces these from a batch of transfers.
struct LeafUpdate {
    std::size_t account;
    Points points;
};

// Counters returned by each algorithm. nodes_recomputed counts hash calls:
// the total work W.
struct RecomputeStats {
    std::size_t nodes_recomputed = 0;
};

// Sequential top-down: apply leaves, sort the affected leaf indices, then
// recurse from the root, descending only into children whose leaf range
// contains updates, and recompute each visited node after its children.
template <NodeHasher H>
RecomputeStats recompute_topdown(NodeTree<H>& tree, std::span<const LeafUpdate> batch);

// ---- shared batch preparation (used by every dedup algorithm) -------------

// Writes every update to its leaf, in batch order (so the last update wins).
// The leaf value is tree.hasher().leaf(account, points): one hash per update.
template <NodeHasher H>
void apply_leaf_updates(NodeTree<H>& tree, std::span<const LeafUpdate> batch);

// 1-indexed positions of the updated leaves, sorted ascending. May contain
// duplicates if a leaf was updated more than once; callers tolerate that.
std::vector<std::size_t> sorted_leaf_positions(std::span<const LeafUpdate> batch);

} // namespace sr
