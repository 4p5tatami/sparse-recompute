#pragma once
// Reference algorithms, kept for comparison. Not the focus of active work.
// Same contract as everything in recompute.hpp.

#include <span>

#include "recompute.hpp"
#include "hashes.hpp"

namespace sr {

// A: for each update, set the leaf and recompute its whole root path.
// Shared ancestors are recomputed once per update. O(k log n) hashes.
template <NodeHasher H>
RecomputeStats recompute_naive(NodeTree<H>& tree, std::span<const LeafUpdate> batch);

// Bottom-up dedup: sort affected leaves, then sweep up one depth at a time, recomputing
// each distinct affected node once. Same node set and hash count as the
// top-down algorithm; differs only in traversal order.
template <NodeHasher H>
RecomputeStats recompute_bottom_up(NodeTree<H>& tree, std::span<const LeafUpdate> batch);

} // namespace sr
