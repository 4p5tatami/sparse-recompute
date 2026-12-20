#pragma once
// The hash functions a Merkle sum tree of Nodes can use, and the tree types
// they make. Each hash provides two operations:
//   leaf(account, points)   -> Node{H(0x00 || account || points), points}
//   (left, right)           -> Node{H(0x01 || left.digest || left.sum ||
//                                         right.digest || right.sum),
//                                   left.sum + right.sum}
// Integers are hashed as 8 little-endian bytes. The leading 0x00 / 0x01 byte
// (domain separation, as in RFC 6962) keeps a leaf digest from ever equalling
// an internal one, so an internal node can't be passed off as a leaf.
//
// Defined in hashes.cpp, so blake3.h and the OpenSSL headers stay out of
// every other file. The calls go into external libraries either way, so
// nothing is lost by not inlining them.
//
// Every algorithm is compiled once per hash (explicit instantiation at the
// end of each .cpp). Adding a hash means adding a type here and one
// instantiation line per algorithm.

#include <concepts>
#include <cstddef>

#include "aggregator.hpp"
#include "tree.hpp"

namespace sr {

// What the algorithms need from a hash: combine two children (HashFn, which
// the generic tree checks) and build a leaf from an account's points.
template <typename H>
concept NodeHasher = HashFn<H, Node> &&
                     requires(const H& h, std::size_t account, Points points) {
                         { h.leaf(account, points) } -> std::same_as<Node>;
                     };

// BLAKE3, the official C implementation. The only hash in use.
struct Blake3Hash {
    Node leaf(std::size_t account, Points points) const;
    Node operator()(const Node& left, const Node& right) const;
};

// SHA-256 from OpenSSL's libcrypto: disabled. With OpenSSL from Strawberry
// Perl and MinGW, test runs crashed at random (likely the per-thread
// EVP_MD_CTX being freed during thread teardown). To bring it back: change
// the #if 0 blocks here and in hashes.cpp, restore find_package(OpenSSL) and
// OpenSSL::Crypto in CMakeLists.txt, add a Sha256Tree instantiation line next
// to each Blake3Tree one, and call run_hash_tests<Sha256Hash>() in the tests.
#if 0
struct Sha256Hash {
    Node leaf(std::size_t account, Points points) const;
    Node operator()(const Node& left, const Node& right) const;
};
#endif

// A Merkle sum tree of Nodes built with H. The algorithms take NodeTree<H>&,
// and H is deduced from the tree passed in.
template <NodeHasher H>
using NodeTree = MerkleTree<Node, H>;

using Blake3Tree = NodeTree<Blake3Hash>;
#if 0
using Sha256Tree = NodeTree<Sha256Hash>;
#endif

} // namespace sr
