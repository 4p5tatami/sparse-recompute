#pragma once
// Node: what every tree node stores. The tree is a Merkle sum tree:
//   - leaf pos = account pos; its sum is that account's points
//   - an internal node's sum is the total points of the accounts below it
//   - every digest covers the sums too, so changing any account's points
//     changes the root digest
// The hash functions that build Nodes are in hashes.hpp.

#include <array>
#include <cstdint>

namespace sr {

// A whole number of points. Integers keep sums exact and identical on every
// machine.
using Points = std::int64_t;

struct Node {
    std::array<std::uint8_t, 32> digest{};
    Points sum = 0;

    bool operator==(const Node&) const = default;
};

} // namespace sr
