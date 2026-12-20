# sparse-recompute

Experimental framework for dependency-constrained incremental tree computation, parallel scheduling, and workload-sensitive performance analysis.

An independent C++20 prototype investigating parallel incremental recomputation of Merkle sum trees:
after a batch of leaf updates to a large Merkle-style tree, recompute every
affected ancestor hash, and measure when splitting that work across CPU
threads actually pays off.

## Algorithms

| Name | Where | Idea |
|---|---|---|
| Naive | `src/baselines/naive.cpp` | Recompute each updated leaf's root path independently; shared ancestors repeated |
| Bottom-up dedup | `src/baselines/bottom_up.cpp` | Sort affected leaves, sweep up one depth at a time, each affected node once |
| **Top-down** | `src/topdown.cpp` | Recurse from the root on sorted slices of updated leaves, descending only into children with updates |
| C1 partitioned | `src/parallel.cpp` | Fixed-depth subtree partition, workers pull tasks via an atomic counter, sequential top merge |
| C2 fork-join (threads) | `src/parallel.cpp` | Top-down recursion forking onto `std::jthread`s, thread budget split by work, grain cutoff |
| C2 fork-join (OpenMP) | `src/parallel.cpp` | Same recursion as OpenMP tasks on a persistent, dynamically scheduled thread team |

All dedup algorithms recompute the same node set (the union of updated
leaves' root paths); they differ in traversal order and in how work is split.
The key comparison is sequential top-down vs. its parallel versions, which
isolates the effect of parallelism from the effect of deduplication.

## Model

- **Accounts.** Leaf `i` is account `i` (ids `1..n`) and holds a whole number
  of points. The tree is a Merkle sum tree: every node stores the total points
  below it, and every BLAKE3 digest covers those sums, so changing any
  account's points changes the root digest.
- **Transfers.** A batch is `k` transfers of points `from -> to`,
  uniform or clustered over the accounts (the benchmark uses k = 500, 1000,
  10000).
- **Check.** `TransferLog::check` runs a batch in order against running point
  counts held in memory and rejects any transfer whose source has too few
  points. It outputs one leaf update per account whose points changed.
- **Commit.** `commit_batch` records an undo log of every node the batch can
  write, then applies the updates with any recompute algorithm. If an
  (injected) fault stops it partway, the log restores the tree to the
  previous state and the batch is replayed.

## Layout

```
include/                 tree, node, hashes, transfers, workload, recompute contract, parallel
include/baselines/       reference algorithms
src/, src/baselines/     implementations
src/main.cpp             demo: batches through check + commit, with faults
tests/correctness.cpp    algorithms vs. a full rebuild; transfers, sums, rollback
tests/hash_deps.cpp      BLAKE3 links and matches its published vector
benchmarks/              benchmark harness -> results/
```

## Build

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
ctest --test-dir build-release --output-on-failure
./build-release/benchmark
```

Defaults to a Release build.

Dependencies:

- **BLAKE3** (official C implementation, pinned release): downloaded and
  built by CMake on first configure, so that step needs network access.
- SHA-256 via OpenSSL is written but disabled (see `include/hashes.hpp`).

Benchmark modes (run from the project root):

```sh
./build-release/benchmark > results/summary.txt   # full sweep; CSV -> results/timings.csv
./build-release/benchmark --quick                  # quick sanity run
```

`results/timings.csv` holds every timed trial; `results/summary.txt` is the
console log (per-configuration tables, then a summary table).

## Results (first run)

**Setup.** Intel Core i5-13600KF (6 P-cores with hyper-threading + 8 E-cores,
20 logical CPUs), Windows 11, MinGW GCC 13.2, Release build. BLAKE3 1.8.9,
about 120–170 ns per internal-node hash. Each configuration: 5 warm-up + 31
timed batches, medians reported. Raw data: `results/timings.csv` and
`results/summary.txt` (all cores); `results/timings_pcores.csv` and
`results/summary_pcores.txt` (pinned to the P-cores).

### Best parallel vs. best sequential

All cores available. "Best sequential" is the faster of top-down and
bottom-up; "best parallel" is the fastest configuration of any parallel
variant. About 5% of transfers are rejected in every configuration.

| n | k | distribution | accounts changed | best sequential | best parallel | speedup |
|---|---|---|---|---|---|---|
| 2^16 | 500 | uniform | 941 | 1,129 µs | 394 µs (partitioned, P=6) | 2.9× |
| 2^16 | 500 | clustered | 916 | 592 µs | 301 µs (OpenMP, P=8) | 2.0× |
| 2^16 | 1,000 | uniform | 1,871 | 1,501 µs | 538 µs (OpenMP, P=8) | 2.8× |
| 2^16 | 1,000 | clustered | 1,766 | 945 µs | 426 µs (partitioned, P=6) | 2.2× |
| 2^16 | 10,000 | uniform | 16,432 | 6,797 µs | 2,223 µs (OpenMP, P=20) | 3.1× |
| 2^16 | 10,000 | clustered | 10,208 | 2,770 µs | 1,322 µs (OpenMP, P=14) | 2.1× |
| 2^20 | 500 | uniform | 950 | 1,587 µs | 511 µs (OpenMP, P=14) | 3.1× |
| 2^20 | 500 | clustered | 924 | 652 µs | 294 µs (OpenMP, P=6) | 2.2× |
| 2^20 | 1,000 | uniform | 1,899 | 2,809 µs | 965 µs (OpenMP, P=20) | 2.9× |
| 2^20 | 1,000 | clustered | 1,786 | 995 µs | 459 µs (OpenMP, P=6) | 2.2× |
| 2^20 | 10,000 | uniform | 18,809 | 20,338 µs | 4,437 µs (partitioned, P=20) | **4.6×** |
| 2^20 | 10,000 | clustered | 11,008 | 2,970 µs | 1,392 µs (OpenMP, P=14) | 2.1× |

### Findings

- **With a real hash, parallel recomputation always wins:** 2.0–4.6× over the
  best sequential algorithm. The parallel versions cost almost nothing when
  they can't split the work: at P=1 they are within 3% of sequential top-down.
- **Deduplication matters as much as threads.** On the largest batch, naive
  recomputation hashes 376,180 nodes in 53 ms; the dedup algorithms hash
  112,172 nodes in about 20 ms.
- **Scaling flattens at 4–5×.** Largest batch (n = 2^20, k = 10,000, uniform),
  median ms:

  | variant | P=2 | P=4 | P=6 | P=8 | P=14 | P=20 |
  |---|---|---|---|---|---|---|
  | partitioned (d=6), all cores | 12.3 | 7.7 | 6.2 | 5.4 | 4.9 | 4.4 |
  | partitioned (d=6), P-cores only | 12.3 | 7.4 | 5.8 | 5.5 | 5.0 | 4.9 |
  | fork-join threads (g=128), all cores | 12.5 | 7.8 | 7.7 | 5.9 | 5.5 | 4.7 |
  | fork-join OpenMP (g=128), all cores | 12.4 | 9.3 | 7.4 | 6.2 | 5.1 | 4.9 |

- **Clustered batches gain less (about 2.1×).** Their updates share most of
  their ancestors, so there are fewer nodes to recompute and less work to
  split.
- **The sequential steps around the recompute now set the limit.** On the
  largest batch, writing and hashing the leaves plus sorting takes 2.2 ms and
  checking the transfers 4.0 ms, against 4.4 ms for the whole parallel recompute.
  Both run single-threaded before any parallel work starts.
- **The E-cores help at high thread counts.** Up to P=6, pinning to the
  P-cores is slightly faster (each thread gets a P-core of its own). Beyond
  that the E-cores add throughput: best speedup on the largest batch is 4.6×
  with all cores and 4.0× on P-cores only, where runs above P=12 have more
  threads than logical CPUs.
- **Small configurations are noisy.** Repeating the sweep moved some
  n = 2^16 and k ≤ 1,000 results by up to about 30%, so differences of that
  size in those rows are not meaningful. The largest configuration was
  stable across runs.
- **A possible cheap gain in hashing.** An internal node hashes 81 bytes
  (tag, two digests, two sums), just over BLAKE3's 64-byte block, so each hash
  costs two compressions. Not yet measured.

## Scope

An isolated in-memory benchmark of a binary Merkle tree over any number of
leaves n, laid out like a segment tree (the benchmark sweeps powers of two).
Not modelled: n-ary hierarchies, insertion/deletion, storage or I/O costs.
