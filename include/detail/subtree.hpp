#pragma once
// Internal: the sequential top-down descent, shared by the sequential
// algorithm and the sequential parts of every parallel variant.
// Not part of the public API (namespace detail).

#include <cstddef>
#include <limits>
#include <span>

#include "hashes.hpp"

namespace sr::detail {

// Recomputes every affected internal node in the subtree rooted at `node`.
//   node      heap index of the subtree root
//   [tl, tr]  1-indexed leaf range covered by `node` (inclusive)
//   affected  sorted 1-indexed leaf positions, all within [tl, tr]
//   final_depth  nodes this many levels below `node` are treated as already
//             final (default: none, the descent runs down to the leaves; the
//             partitioned variant passes its partition depth for the top merge)
// Leaves (tl == tr) are never recomputed: apply_leaf_updates already set them.
// Returns the number of nodes recomputed.
// Instantiated for each hash in topdown.cpp.
template <NodeHasher H>
std::size_t recompute_subtree(NodeTree<H>& tree, std::size_t node,
                              std::span<const std::size_t> affected,
                              std::size_t tl, std::size_t tr,
                              std::size_t final_depth = std::numeric_limits<std::size_t>::max());

} // namespace sr::detail
