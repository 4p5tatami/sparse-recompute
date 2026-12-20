#include "recompute.hpp"
#include "detail/subtree.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

// Sequential top-down recomputation, plus the batch-preparation helpers
// shared by every dedup algorithm. Declarations and contract in recompute.hpp.

namespace sr {

template <NodeHasher H>
void apply_leaf_updates(NodeTree<H>& tree, std::span<const LeafUpdate> batch) {
    for (const LeafUpdate& update : batch) {
        tree.set_leaf(update.account, tree.hasher().leaf(update.account, update.points));
    }
}

std::vector<std::size_t> sorted_leaf_positions(std::span<const LeafUpdate> batch) {
    std::vector<std::size_t> positions(batch.size());
    std::ranges::transform(batch, positions.begin(), &LeafUpdate::account);
    std::ranges::sort(positions);
    return positions;
}

template <NodeHasher H>
std::size_t detail::recompute_subtree(NodeTree<H>& tree, std::size_t node,
                                      std::span<const std::size_t> affected,
                                      std::size_t tl, std::size_t tr,
                                      std::size_t final_depth) {
    // A leaf, a node at the cutoff depth, or nothing below: already final.
    if (tl == tr || final_depth == 0 || affected.empty()) return 0;

    // Left child covers [tl, tm], right child [tm + 1, tr].
    const std::size_t tm = tl + (tr - tl) / 2;
    const auto split = static_cast<std::size_t>(
        std::ranges::upper_bound(affected, tm) - affected.begin());

    std::size_t recomputed = 0;
    recomputed += recompute_subtree(tree, 2 * node, affected.first(split), tl, tm,
                                    final_depth - 1);
    recomputed += recompute_subtree(tree, 2 * node + 1, affected.subspan(split), tm + 1, tr,
                                    final_depth - 1);
    tree.recompute_node(node);  // both children are final at this point
    return recomputed + 1;
}

template <NodeHasher H>
RecomputeStats recompute_topdown(NodeTree<H>& tree, std::span<const LeafUpdate> batch) {
    apply_leaf_updates(tree, batch);
    const std::vector<std::size_t> affected = sorted_leaf_positions(batch);
    return {detail::recompute_subtree(tree, 1, affected, 1, tree.leaves())};
}

// ---- explicit instantiation: one copy of each template per hash ------------
// Other .cpp files see only the declarations, so these are the copies their
// calls link to. recompute_subtree is listed too: parallel.cpp calls it.

template void apply_leaf_updates(Blake3Tree&, std::span<const LeafUpdate>);

template std::size_t detail::recompute_subtree(Blake3Tree&, std::size_t,
                                               std::span<const std::size_t>, std::size_t,
                                               std::size_t, std::size_t);

template RecomputeStats recompute_topdown(Blake3Tree&, std::span<const LeafUpdate>);

} // namespace sr
