#pragma once
// Parallel recomputation. Same contract as recompute.hpp, and
// nodes_recomputed equals the sequential top-down's for the same batch:
// parallelism changes who does the work, not how much.
//
// Why no locks are needed on the tree (all three variants):
//   - every thread writes only nodes inside the subtree it owns, and distinct
//     vector elements are distinct memory locations;
//   - leaves are written before any thread starts (starting a thread makes
//     everything before it visible to that thread);
//   - a parent is hashed only after its children's threads/tasks are joined
//     (joining makes everything the child did visible to the joiner).

#include <cstddef>
#include <span>

#include "recompute.hpp"
#include "hashes.hpp"

namespace sr {

struct ForkJoinConfig {
    std::size_t max_threads = 4;  // upper bound on threads running at once (>= 1)
    std::size_t grain = 64;       // only fork a branch carrying >= grain updates
};

struct PartitionConfig {
    std::size_t threads = 4;          // workers, including the calling thread (>= 1)
    std::size_t partition_depth = 4;  // tasks are subtrees rooted at this depth
                                      // (or leaves above it; 0 = one task)
};

// C2-threads: the top-down recursion, forking the left child onto a new
// std::jthread where both children have >= grain updates and thread budget
// remains. The budget is split between branches in proportion to their
// update counts. Threads are created per call; no work stealing.
template <NodeHasher H>
RecomputeStats recompute_forkjoin_threads(NodeTree<H>& tree, std::span<const LeafUpdate> batch,
                                          const ForkJoinConfig& config);

// C2-omp: the same recursion with OpenMP tasks. The runtime keeps a thread
// team alive between calls and schedules tasks dynamically onto it, instead
// of creating threads per call.
template <NodeHasher H>
RecomputeStats recompute_forkjoin_omp(NodeTree<H>& tree, std::span<const LeafUpdate> batch,
                                      const ForkJoinConfig& config);

// C1: affected subtrees at partition_depth become tasks, pulled by a fixed
// set of workers through a shared atomic counter; after all workers finish,
// the top partition_depth levels are recomputed sequentially.
template <NodeHasher H>
RecomputeStats recompute_partitioned(NodeTree<H>& tree, std::span<const LeafUpdate> batch,
                                     const PartitionConfig& config);

} // namespace sr
