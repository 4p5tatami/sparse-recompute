#include "workload.hpp"

#include <algorithm>
#include <cassert>
#include <random>

namespace sr {

namespace {  // internal helpers, invisible outside this .cpp

constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ull;

// splitmix64 finalizer: a fast, well-mixed bijection on 64-bit integers.
std::uint64_t splitmix64(std::uint64_t x) {
    x += kGolden;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Map a random 64-bit value to [0, n) with Lemire's multiply-shift, using the
// top 32 bits so the product fits in 64 bits (no __int128, which MSVC lacks).
// Bias is at most n / 2^32: negligible for n <= 2^20-ish trees.
std::size_t bounded(std::uint64_t x, std::size_t n) {
    assert(n >= 1 && n <= (std::uint64_t{1} << 32));
    return static_cast<std::size_t>(((x >> 32) * n) >> 32);
}

} // namespace

std::uint64_t derive_seed(std::uint64_t base, std::uint64_t stream) {
    return splitmix64(base ^ splitmix64(stream));
}

std::vector<Points> make_points(std::size_t n, std::uint64_t seed, Points max_points) {
    assert(max_points >= 0);
    std::mt19937_64 rng(seed);
    std::vector<Points> points(n);
    const auto range = static_cast<std::size_t>(max_points) + 1;  // [0, max_points]
    for (Points& b : points) b = static_cast<Points>(bounded(rng(), range));
    return points;
}

std::vector<Transfer> make_batch(const BatchSpec& spec, std::size_t n, std::uint64_t seed) {
    assert(n >= 1 && spec.max_amount >= 1);
    // mt19937_64's output sequence is fixed by the standard: portable.
    std::mt19937_64 rng(seed);

    // Clustered windows, chosen once per batch: [start, start + width), wrapping.
    const std::size_t width = std::min(spec.cluster_width, n);
    std::vector<std::size_t> starts;
    if (spec.dist == Distribution::Clustered) {
        assert(spec.clusters >= 1);
        starts.resize(spec.clusters);
        for (std::size_t& start : starts) start = bounded(rng(), n);
    }

    // One account in [1, n], following the distribution.
    auto pick = [&]() -> std::size_t {
        if (spec.dist == Distribution::Uniform) return 1 + bounded(rng(), n);
        const std::size_t start = starts[bounded(rng(), starts.size())];
        const std::size_t offset = bounded(rng(), width);
        return 1 + (start + offset) % n;  // wrap mod n, then shift to 1-indexed
    };

    std::vector<Transfer> batch;
    batch.reserve(spec.k);
    for (std::size_t j = 0; j < spec.k; ++j) {
        const std::size_t from = pick();
        std::size_t to = pick();
        if (to == from && n >= 2) to = to % n + 1;  // the next account, wrapping
        const auto amount =
            static_cast<Points>(1 + bounded(rng(), static_cast<std::size_t>(spec.max_amount)));
        batch.push_back({from, to, amount});
    }
    return batch;
}

} // namespace sr
