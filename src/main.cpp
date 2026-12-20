// Small demo of the pipeline: build a tree of accounts holding points, then
// check a few batches of point transfers and commit them, with injected faults
// so some commits roll back and replay.

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "transfers.hpp"
#include "parallel_recompute.hpp"
#include "workload.hpp"

using namespace sr;

int main() {
    constexpr std::size_t n = 100'000;
    constexpr std::uint64_t seed = 42;

    Blake3Tree tree = make_account_tree<Blake3Hash>(make_points(n, derive_seed(seed, 0)));
    std::printf("%zu accounts, %lld points in total\n\n", tree.leaves(),
                static_cast<long long>(tree.root().sum));

    TransferLog transfer_log;
    FaultInjector faults(/*probability=*/0.3, /*seed=*/seed);
    const ForkJoinConfig fj{.max_threads = 4, .grain = 64};
    auto apply = [&](Blake3Tree& t, std::span<const LeafUpdate> u) {
        return recompute_forkjoin_threads(t, u, fj);
    };

    for (std::uint64_t i = 0; i < 8; ++i) {
        const BatchSpec spec{.k = 1000, .dist = i % 2 ? Distribution::Clustered
                                                      : Distribution::Uniform};
        const CheckedBatch vb =
            transfer_log.check(tree, make_batch(spec, n, derive_seed(seed, 1 + i)));
        const CommitResult r = commit_batch(tree, vb.updates, apply, faults, /*max_attempts=*/3);
        if (!r.committed) transfer_log.abandon_last_batch();

        std::printf("batch %llu: %4zu accepted, %3zu rejected, %4zu accounts changed, "
                    "%s after %zu attempt(s), %zu rollback(s), total %lld\n",
                    static_cast<unsigned long long>(i), vb.accepted, vb.rejected,
                    vb.updates.size(), r.committed ? "committed" : "ABANDONED", r.attempts,
                    r.rollbacks, static_cast<long long>(tree.root().sum));  // never changes
    }
    std::printf("\ntransfer history: %zu transfers\n", transfer_log.history().size());
    return 0;
}
