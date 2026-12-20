#include "baselines/baselines.hpp"

#include <cstddef>

namespace sr {

template <NodeHasher H>
RecomputeStats recompute_naive(NodeTree<H>& tree, std::span<const LeafUpdate> batch) {
    std::size_t nodes_recomputed = 0;

    for (const LeafUpdate& update : batch) {
        tree.set_leaf(update.account, tree.hasher().leaf(update.account, update.points));
        // Walk from the leaf's parent up to and including the root (index 1).
        for (std::size_t parent = tree.leaf_node(update.account) / 2; parent >= 1; parent /= 2) {
            tree.recompute_node(parent);
            ++nodes_recomputed;
        }
    }
    return {nodes_recomputed};
}

template RecomputeStats recompute_naive(Blake3Tree&, std::span<const LeafUpdate>);

} // namespace sr
