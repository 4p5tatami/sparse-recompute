#pragma once
// Merkle tree over an arbitrary number of leaves, laid out segment-tree style.
//   - root at index 1 (index 0 unused)
//   - children of v at 2*v and 2*v+1
//   - node v covers leaves [tl, tr], 1-indexed (the root covers [1, n]); it
//     is a leaf when tl == tr and is internal otherwise, with
//     tm = (tl + tr) / 2 splitting it into [tl, tm] and [tm+1, tr]
//   - leaves are NOT at a contiguous index range, and not all at one depth
//     (they sit on the last two levels). leaf_node(pos) gives a leaf's heap
//     index from a table built once in the constructor.
//   - a node's children have larger heap indices than it, so recomputing
//     nodes in descending index order always sees final children
//   - storage is 4n slots, the usual segment-tree bound; some slots are unused

#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <vector>

namespace sr {

// A digest the tree can store: default-constructible (fills empty slots),
// copyable, and comparable with == (trees are compared in tests).
template <typename T>
concept Digest = std::regular<T>;

// A hash that combines two child digests into the parent digest:
// h(left, right) -> T. regular_invocable also says h must not change its
// arguments and must give the same result for the same inputs.
template <typename H, typename T>
concept HashFn = std::regular_invocable<const H&, const T&, const T&> &&
                 std::convertible_to<std::invoke_result_t<const H&, const T&, const T&>, T>;

template <Digest T, HashFn<T> H>
class MerkleTree {
public:
    explicit MerkleTree(std::size_t n, H h = H{})
        : n_(n), t_(4 * n), leaf_node_(n + 1), h_(std::move(h)) {
        assert(n >= 1);
        index_leaves_rec(1, 1, n_);
    }

    // Number of leaves, n. Leaf positions run 1..n.
    [[nodiscard]] std::size_t leaves() const { return n_; }
    [[nodiscard]] const T& root() const { return t_[1]; }

    // The hash object, for callers that build leaf values with it.
    [[nodiscard]] const H& hasher() const { return h_; }

    // Heap index of leaf pos in [1, n]. Its depth is std::bit_width(index) - 1.
    [[nodiscard]] std::size_t leaf_node(std::size_t pos) const {
        assert(pos >= 1 && pos <= n_);
        return leaf_node_[pos];
    }

    // Raw heap-index access. The caller must know what v covers; the index
    // alone does not say whether v is a leaf or an internal node.
    [[nodiscard]] const T& node(std::size_t v) const {
        assert(v >= 1 && v < t_.size());
        return t_[v];
    }
    [[nodiscard]] T& node(std::size_t v) {
        assert(v >= 1 && v < t_.size());
        return t_[v];
    }

    // Set leaf i (1-indexed) to a[i-1] (a.size() == n) and hash every internal node.
    void build(std::span<const T> a) {
        assert(a.size() == n_);
        build_rec(a, 1, 1, n_);
    }

    // Set leaf pos in [1, n] and rehash its path to the root.
    void update(std::size_t pos, const T& val) {
        assert(pos >= 1 && pos <= n_);
        update_rec(1, 1, n_, pos, val);
    }

    // Set leaf pos in [1, n] only; ancestors stay stale until an algorithm
    // (or rebuild_all) recomputes them.
    void set_leaf(std::size_t pos, const T& val) {
        t_[leaf_node(pos)] = val;
    }

    // t[v] = h(children of v). v must be internal; the tree can't check that
    // without knowing v's range, so it only checks the children are in bounds.
    void recompute_node(std::size_t v) {
        assert(v >= 1 && 2 * v + 1 < t_.size());
        t_[v] = h_(t_[2 * v], t_[2 * v + 1]);
    }

    // Rehash every internal node from the current leaves. Correctness oracle.
    void rebuild_all() { rebuild_rec(1, 1, n_); }

    // Compares contents, not the hash object (H may not have ==). Equal t_
    // means equal size (4n), so n and leaf_node_ match too.
    bool operator==(const MerkleTree& o) const { return t_ == o.t_; }

private:
    void index_leaves_rec(std::size_t v, std::size_t tl, std::size_t tr) {
        if (tl == tr) {
            leaf_node_[tl] = v;
            return;
        }
        std::size_t tm = tl + (tr - tl) / 2;
        index_leaves_rec(2 * v, tl, tm);
        index_leaves_rec(2 * v + 1, tm + 1, tr);
    }

    void build_rec(std::span<const T> a, std::size_t v, std::size_t tl, std::size_t tr) {
        if (tl == tr) {
            t_[v] = a[tl - 1];  // a is a 0-indexed span, tl is 1-indexed
            return;
        }
        std::size_t tm = tl + (tr - tl) / 2;
        build_rec(a, 2 * v, tl, tm);
        build_rec(a, 2 * v + 1, tm + 1, tr);
        recompute_node(v);
    }

    void update_rec(std::size_t v, std::size_t tl, std::size_t tr, std::size_t pos, const T& val) {
        if (tl == tr) {
            t_[v] = val;
            return;
        }
        std::size_t tm = tl + (tr - tl) / 2;
        if (pos <= tm) update_rec(2 * v, tl, tm, pos, val);
        else           update_rec(2 * v + 1, tm + 1, tr, pos, val);
        recompute_node(v);
    }

    void rebuild_rec(std::size_t v, std::size_t tl, std::size_t tr) {
        if (tl == tr) return;
        std::size_t tm = tl + (tr - tl) / 2;
        rebuild_rec(2 * v, tl, tm);
        rebuild_rec(2 * v + 1, tm + 1, tr);
        recompute_node(v);
    }

    // Members are initialized in declaration order: n_ first, because the
    // constructor body reads it.
    std::size_t n_;
    std::vector<T> t_;
    std::vector<std::size_t> leaf_node_;  // leaf_node_[pos], pos in [1, n]; [0] unused
    [[no_unique_address]] H h_;  // a stateless functor takes no space
};

} // namespace sr
