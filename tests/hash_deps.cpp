// Smoke test for the hash dependency: BLAKE3 links and gives the published
// digest for "abc". Run via ctest. (SHA-256 disabled: see hashes.hpp.)

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>

#include <blake3.h>

namespace {

using Digest32 = std::array<std::uint8_t, 32>;

Digest32 blake3_of(std::string_view msg) {
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, msg.data(), msg.size());
    Digest32 out{};
    blake3_hasher_finalize(&hasher, out.data(), out.size());
    return out;
}

bool matches(const char* name, const Digest32& got, const char* expected_hex) {
    char hex[65];
    for (std::size_t i = 0; i < got.size(); ++i) std::snprintf(hex + 2 * i, 3, "%02x", got[i]);
    const bool ok = std::strcmp(hex, expected_hex) == 0;
    std::printf("%-8s %s %s\n", name, hex, ok ? "ok" : "MISMATCH");
    return ok;
}

} // namespace

int main() {
    std::printf("BLAKE3 %s\n", blake3_version());
    bool ok = true;
    ok &= matches("blake3", blake3_of("abc"),
                  "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85");
    return ok ? 0 : 1;
}
