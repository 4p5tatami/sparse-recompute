#pragma once
// Deterministic workload generation: starting points per account and batches
// of transfers.
//
// Everything here is a pure function of its seed, and the output is
// identical across compilers and standard libraries (no std::*_distribution,
// whose algorithms are implementation-defined). "Seed 42" means the same
// accounts and batches on every machine.
//
// Seed scheme used by tests and the benchmark:
//   points seed  = derive_seed(base, 0)
//   batch i  seed = derive_seed(base, 1 + i)

#include <cstddef>
#include <cstdint>
#include <vector>

#include "aggregator.hpp"
#include "transfers.hpp"

namespace sr {

// Independent sub-seed for a numbered stream (points, batch 0, batch 1, ...).
// Rerunning batch i does not require replaying batches 0..i-1.
std::uint64_t derive_seed(std::uint64_t base, std::uint64_t stream);

// Starting points of n accounts, uniform in [0, max_points].
// points[i] belongs to account i + 1. Feed to make_account_tree.
std::vector<Points> make_points(std::size_t n, std::uint64_t seed,
                                  Points max_points = 100'000);

enum class Distribution {
    Uniform,    // both accounts of a transfer picked uniformly from [1, n]
    Clustered,  // both accounts fall into a few random windows of accounts
};

struct BatchSpec {
    std::size_t k = 1000;  // transfers per batch; the benchmark uses 500, 1000, 10000
    Distribution dist = Distribution::Uniform;
    // Each amount is uniform in [1, max_amount] points. With the default
    // starting points (up to 100,000) and 10,000 here, a few percent of
    // transfers find their source short of points and are rejected.
    Points max_amount = 10'000;
    // Clustered only:
    std::size_t clusters = 4;          // number of windows
    std::size_t cluster_width = 4096;  // accounts per window (capped at n)
};

// k transfers between accounts in [1, n]. When n >= 2, from != to. The same
// account can appear in many transfers of one batch; TransferLog::check runs
// them in order.
std::vector<Transfer> make_batch(const BatchSpec& spec, std::size_t n, std::uint64_t seed);

} // namespace sr
