#include "transfers.hpp"

#include <algorithm>
#include <cassert>
#include <vector>

namespace sr {

template <NodeHasher H>
NodeTree<H> make_account_tree(std::span<const Points> points) {
    NodeTree<H> tree(points.size());
    std::vector<Node> leaves(points.size());
    for (std::size_t account = 1; account <= points.size(); ++account) {
        leaves[account - 1] = tree.hasher().leaf(account, points[account - 1]);
    }
    tree.build(leaves);
    return tree;  // returned without copying (named return value optimization or move)
}

template <NodeHasher H>
CheckedBatch TransferLog::check(const NodeTree<H>& tree, std::span<const Transfer> transfers) {
    pending_.clear();
    last_batch_begin_ = history_.size();
    const std::size_t batch = batches_++;

    // The running points of `account`: the committed count the first time
    // the batch touches it, then whatever earlier transfers left.
    // References into an unordered_map stay valid when it grows (only
    // iterators are invalidated), so `from` below survives inserting `to`.
    auto running = [&](std::size_t account) -> Points& {
        auto [it, inserted] = pending_.try_emplace(account, 0);
        if (inserted) it->second = points_of(tree, account);
        return it->second;
    };

    CheckedBatch result;
    for (const Transfer& t : transfers) {
        assert(t.from >= 1 && t.from <= tree.leaves());
        assert(t.to >= 1 && t.to <= tree.leaves());
        Points& from = running(t.from);
        TransferStatus status = TransferStatus::NotEnoughPoints;
        if (t.amount > 0 && from >= t.amount) {
            from -= t.amount;
            running(t.to) += t.amount;
            status = TransferStatus::Accepted;
            ++result.accepted;
        } else {
            ++result.rejected;
        }
        history_.push_back({batch, t, status});
    }

    // One update per account whose points actually changed. Sorted, because
    // unordered_map's order differs between runs and standard libraries.
    for (const auto& [account, points] : pending_) {
        if (points != points_of(tree, account)) result.updates.push_back({account, points});
    }
    std::ranges::sort(result.updates, {}, &LeafUpdate::account);
    return result;
}

void TransferLog::abandon_last_batch() {
    for (std::size_t i = last_batch_begin_; i < history_.size(); ++i) {
        if (history_[i].status == TransferStatus::Accepted) {
            history_[i].status = TransferStatus::Abandoned;
        }
    }
}

// ---- explicit instantiation: one copy per hash ---------------------------------

template Blake3Tree make_account_tree<Blake3Hash>(std::span<const Points>);

template CheckedBatch TransferLog::check(const Blake3Tree&, std::span<const Transfer>);

} // namespace sr
