#include "hashes.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>

#include <blake3.h>
#if 0  // SHA-256 disabled: see hashes.hpp
#include <openssl/evp.h>
#endif

namespace sr {

namespace {

// ---- the bytes that get hashed -----------------------------------------------

constexpr std::uint8_t kLeafTag = 0x00;
constexpr std::uint8_t kInternalTag = 0x01;

// Writes x as 8 little-endian bytes at out[0..8). Shifting, not memcpy, so the
// bytes (and so every digest) are the same on any machine.
void put_u64(std::uint8_t* out, std::uint64_t x) {
    for (int i = 0; i < 8; ++i) out[i] = static_cast<std::uint8_t>(x >> (8 * i));
}

using LeafInput = std::array<std::uint8_t, 1 + 8 + 8>;
using InternalInput = std::array<std::uint8_t, 1 + 2 * (32 + 8)>;

LeafInput leaf_input(std::size_t account, Points points) {
    LeafInput in{};
    in[0] = kLeafTag;
    put_u64(&in[1], account);
    put_u64(&in[9], static_cast<std::uint64_t>(points));  // two's complement bits
    return in;
}

InternalInput internal_input(const Node& left, const Node& right) {
    InternalInput in{};
    std::size_t at = 0;
    in[at++] = kInternalTag;
    for (const Node* child : {&left, &right}) {
        for (std::uint8_t b : child->digest) in[at++] = b;
        put_u64(&in[at], static_cast<std::uint64_t>(child->sum));
        at += 8;
    }
    return in;
}

// ---- BLAKE3 -------------------------------------------------------------------

void blake3_into(std::span<const std::uint8_t> in, Node& out) {
    // The hasher lives on this thread's stack: no shared state between threads.
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, in.data(), in.size());
    blake3_hasher_finalize(&hasher, out.digest.data(), out.digest.size());
}

#if 0  // SHA-256 disabled: see hashes.hpp
// ---- SHA-256 (OpenSSL) ------------------------------------------------------------

// unique_ptr with a custom deleter: OpenSSL objects are freed with OpenSSL's
// own functions, not delete.
struct MdFree {
    void operator()(EVP_MD* md) const { EVP_MD_free(md); }
};
struct CtxFree {
    void operator()(EVP_MD_CTX* ctx) const { EVP_MD_CTX_free(ctx); }
};

// Looking SHA-256 up by name has a cost in OpenSSL 3 (EVP_sha256() repeats it
// on every use), so fetch it once. A function-local static is initialized
// exactly once even if several threads get here first, and is freed at exit.
const EVP_MD* sha256_md() {
    static const std::unique_ptr<EVP_MD, MdFree> md(EVP_MD_fetch(nullptr, "SHA256", nullptr));
    return md.get();
}

// A digest context is mutable state, so each thread gets its own, created on
// first use and freed when the thread exits. Reusing it avoids the heap
// allocation (and contention between threads) that EVP_Digest makes per call.
EVP_MD_CTX* thread_ctx() {
    thread_local const std::unique_ptr<EVP_MD_CTX, CtxFree> ctx(EVP_MD_CTX_new());
    return ctx.get();
}

void sha256_into(std::span<const std::uint8_t> in, Node& out) {
    EVP_MD_CTX* ctx = thread_ctx();
    unsigned int len = 0;
    const bool ok = ctx != nullptr && sha256_md() != nullptr &&
                    EVP_DigestInit_ex2(ctx, sha256_md(), nullptr) == 1 &&
                    EVP_DigestUpdate(ctx, in.data(), in.size()) == 1 &&
                    EVP_DigestFinal_ex(ctx, out.digest.data(), &len) == 1 &&
                    len == out.digest.size();
    if (!ok) {
        // Only a broken OpenSSL install gets here. Throwing would not help:
        // this runs inside worker threads and OpenMP tasks, where an escaping
        // exception calls std::terminate anyway. Stop with a clear message.
        std::fputs("sr: SHA-256 via OpenSSL failed\n", stderr);
        std::abort();
    }
}

#endif

} // namespace

Node Blake3Hash::leaf(std::size_t account, Points points) const {
    Node out;
    blake3_into(leaf_input(account, points), out);
    out.sum = points;
    return out;
}

Node Blake3Hash::operator()(const Node& left, const Node& right) const {
    Node out;
    blake3_into(internal_input(left, right), out);
    out.sum = left.sum + right.sum;
    return out;
}

#if 0  // SHA-256 disabled: see hashes.hpp
Node Sha256Hash::leaf(std::size_t account, Points points) const {
    Node out;
    sha256_into(leaf_input(account, points), out);
    out.sum = points;
    return out;
}

Node Sha256Hash::operator()(const Node& left, const Node& right) const {
    Node out;
    sha256_into(internal_input(left, right), out);
    out.sum = left.sum + right.sum;
    return out;
}
#endif

} // namespace sr
