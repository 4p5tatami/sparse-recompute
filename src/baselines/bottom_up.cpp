#include "baselines/baselines.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <iterator>
#include <vector>

namespace sr {

template <NodeHasher H>
RecomputeStats recompute_bottom_up(NodeTree<H>& tree, std::span<const LeafUpdate> batch) {
    apply_leaf_updates(tree, batch);

    // Leaves sit on (at most) the last two depths, so they can't all start in
    // one level. Bucket their heap indices by depth: a node's depth is
    // bit_width(index) - 1. Within one depth, heap indices increase left to
    // right, so sorted positions give sorted buckets.
    std::vector<std::vector<std::size_t>> leaves_at;  // leaves_at[d], ascending
    for (const std::size_t pos : sorted_leaf_positions(batch)) {
        const std::size_t v = tree.leaf_node(pos);
        const auto d = static_cast<std::size_t>(std::bit_width(v)) - 1;
        if (leaves_at.size() <= d) leaves_at.resize(d + 1);
        leaves_at[d].push_back(v);
    }

    // `internal` = affected internal nodes at depth d, sorted and distinct.
    // Their children are all at depth d + 1 and were finished in the previous
    // round, so they can be recomputed now. Then their parents, together with
    // the parents of the updated leaves at depth d, make up depth d - 1.
    // Allocated once and reused; clear() keeps the capacity.
    std::vector<std::size_t> internal, level, parents;
    std::size_t nodes_recomputed = 0;
    for (std::size_t d = leaves_at.size(); d-- > 0;) {
        for (const std::size_t node : internal) tree.recompute_node(node);
        nodes_recomputed += internal.size();
        if (d == 0) break;  // that was the root

        // Leaves and internal nodes at one depth are disjoint, and both lists
        // are sorted, so the merge is sorted too; x -> x/2 keeps the order,
        // so nodes sharing a parent are adjacent and dedup is a back() check.
        level.clear();
        std::ranges::merge(internal, leaves_at[d], std::back_inserter(level));
        parents.clear();
        for (const std::size_t node : level) {
            const std::size_t parent = node / 2;
            if (parents.empty() || parents.back() != parent) parents.push_back(parent);
        }
        internal.swap(parents);
    }
    return {nodes_recomputed};
}

template RecomputeStats recompute_bottom_up(Blake3Tree&, std::span<const LeafUpdate>);

} // namespace sr
