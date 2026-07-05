# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**lapidary** (formerly **maph**; "Modern Approximate Perfect Hashing") is a C++23 research playground for perfect hash functions and related approximate data structures. The library is organized around concepts: a concept defines a contract; algorithms are interchangeable implementations; benchmarks compare them along concept-relevant axes (bits per key, query latency, build time, false positive rate).

It is not a production library. For Python/R users, see `../code/phobic/` (standalone C11 package for PHOBIC).

Requires GCC 13+ or Clang 16+ for `std::expected` and C++20 concepts.

## Build and test

```bash
mkdir -p build && cd build
cmake .. -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=ON
make -j$(nproc)

# Run all tests
ctest --output-on-failure

# Run a single test binary or tag
./tests/v3/test_v3_phobic
./tests/v3/test_v3_perfect_hash "[bbhash]"

# Coverage / sanitizers
cmake .. -DBUILD_TESTS=ON -DENABLE_COVERAGE=ON && make -j v3_coverage
cmake .. -DBUILD_TESTS=ON -DENABLE_SANITIZERS=ON && make -j

# Benchmarks
./benchmarks/bench_phf 10000 100000 1000000    # all PHF algorithms, all key scales
./benchmarks/bench_filter 10000 100000         # membership filters
```

CMake options: `BUILD_TESTS`, `BUILD_BENCHMARKS`, `ENABLE_COVERAGE`, `ENABLE_SANITIZERS` (all OFF by default).

## Header layout

Header-only. Every `.hpp` has a single responsibility. Adding a new algorithm is one file plus a benchmark entry.

```
include/lapidary/
    core.hpp                              strong types, error, result<T>
    concepts/
        perfect_hash_function.hpp         slot_for, num_keys, range_size, serialize
        membership_oracle.hpp             verify(key) -> bool, bits_per_key, memory_bytes
        approximate_map.hpp               contains, slot_for -> optional, num_keys, range_size
        retrieval.hpp                     stores a value function v: S -> {0,1}^m
        codec.hpp                         logical value alphabet V <-> stored bit patterns
    detail/
        serialization.hpp                 phf_serial namespace, magic/version constants
        hash.hpp                          phf_remix (splitmix64), phf_hash_with_seed (FNV-1a+seed)
        fingerprint_hash.hpp              membership_fingerprint (for approximate filters)
        gf2.hpp                           GF(2)^M linear-algebra toolkit
        cuckoo_orient.hpp                 cuckoo orientation primitive behind shock_hash
        packed_value_array.hpp            bit-packed value storage for retrieval/filters
    algorithms/
        phobic.hpp                        PHOBIC, pilot-based (2024)
        recsplit.hpp                      RecSplit, recursive splitting
        chd.hpp                           Compress-Hash-Displace
        bbhash.hpp                        Multi-level bitsets + rank queries
        fch.hpp                           Fox-Chazelle-Heath displacement
        pthash.hpp                        PTHash (limited to small key sets)
        shock_hash.hpp                    ShockHash (Lehmann-Sanders-Walzer), cuckoo-based
    filters/
        packed_fingerprint.hpp            k-bit fingerprints packed by slot
        xor_filter.hpp                    3-wise xor filter (standalone membership; see Concepts caveat)
        binary_fuse_filter.hpp            binary fuse filter (Graf-Lemire)
        ribbon_filter.hpp                 Homogeneous ribbon retrieval
    retrieval/
        phf_value_array.hpp               PHF slot -> packed value array
        ribbon_retrieval.hpp              ribbon_filter generalized to user-provided values
        encoded_retrieval.hpp             any retrieval composed with any codec
    codecs/
        dense_codec.hpp                   no free codespace: every M-bit pattern decodes
        padded_codec.hpp                  patterns 0..k-1 for an alphabet of size k
        prefix_codec.hpp                  prefix codewords per logical value
    composition/
        perfect_filter.hpp                PHF + packed_fingerprint = approximate_map
        padded_phf.hpp                    minimal PHF wrapped to a padded range
        partitioned.hpp                   sharded PHF over inner per-shard PHFs
        bloomier.hpp                      Bloomier map: stored values for members
```

## Concepts

**`perfect_hash_function`**: `slot_for(key) -> slot_index` (non-optional). For keys in the build set, returns a unique slot in `[0, range_size())`. For keys not in the set, returns an arbitrary valid index. No membership verification happens at this layer.

**`membership_oracle`**: `verify(key) -> bool`. Approximate membership with bounded false positive rate. xor_filter and ribbon_filter answer membership standalone, though neither currently satisfies the formal concept: their `bits_per_key(key_count)` takes an argument where the concept requires a nullary `bits_per_key()`.

**`approximate_map`**: `contains(key) -> bool` plus `slot_for(key) -> optional<slot_index>`. Combines a PHF with membership verification. `perfect_filter<PHF, FPBits>` is the canonical instance. Space: `c + log2(1/eps)` bits/key where `c` is the PHF's space. Beats Bloom filters (`1.44 * log2(1/eps)`) when `eps < 2^-(c/0.44)`. At c=2.7 (PHOBIC), that's `eps < 1.4%`.

**`retrieval`**: stores a value function `v: S -> {0,1}^m` over the build set. phf_value_array, ribbon_retrieval, and encoded_retrieval implement it.

**`codec`**: mediates between a user's logical value alphabet V and the bit patterns a retrieval stores; implementations in `codecs/` (dense, padded, prefix).

## Algorithms at a glance (from bench_phf, pure PHF bits/key)

| Algorithm | Bits/key | Query | Notes |
|-----------|---------:|------:|-------|
| ShockHash | ~1.5 (128) / ~2.1 (64) | med | Non-minimal (range ~1.85x at 1M); best raw bits/key; needs load-factor back-off at scale. |
| PHOBIC    | ~2.7     | fast  | Best space among minimal PHFs. Slow build at scale (pilot search). |
| BBHash    | ~6 (theoretical) / ~27 (current 3-level) | fast  | O(1) rank queries. NumLevels=3 too few for >100K. |
| PTHash    | ~81      | fast  | Limited to small key sets (<100 in current impl). |
| RecSplit  | ~96      | med   | Simplified implementation; far from paper's 1.8 bits/key. |
| CHD       | ~134     | med   | Proven reliability, large displacement table. |
| FCH       | ~200     | med   | Educational. |

See `docs/OPTIMIZATION_NOTES.md` for what's left to improve.

## Adding a new algorithm

1. Create `include/lapidary/algorithms/<name>.hpp` with a class satisfying `perfect_hash_function`.
2. Provide a nested `builder` satisfying `phf_builder`: `.add()`, `.add_all()`, `.with_seed()`, `.build() -> result<T>`.
3. Retry with a different seed on build failure. No overflow, no fingerprints (those come from `composition/perfect_filter.hpp`).
4. Use `detail/serialization.hpp` for the magic/version header; unique `ALGORITHM_ID` (PHOBIC=6).
5. Add `static_assert(perfect_hash_function<your_type>);` at the bottom of the file.
6. Test: follow the pattern in `tests/v3/test_phobic.cpp` (bijectivity, space, determinism, serialization round-trip, `perfect_filter` composition).
7. Benchmark: add a case to `benchmarks/bench_phf.cpp`.

## Adding a new filter

1. Create `include/lapidary/filters/<name>.hpp` with a class satisfying `membership_oracle`.
2. `build(keys)` constructs; `verify(key) -> bool` queries.
3. For serialization, follow the conventions in the other filter headers.
4. If the filter is composable with a PHF to form an `approximate_map`, it may also be used via `composition/perfect_filter.hpp` (which is currently specialized to `packed_fingerprint_array`).

## Testing

**Catch2 v3**. One test file per header. Tags follow the component name (`[core]`, `[phobic]`, `[bbhash]`, `[ribbon]`, `[binary_fuse]`, `[shock_hash]`, `[bloomier]`, `[gf2]`, `[retrieval]`, `[prefix_codec]`, ...); list them all with `./tests/v3/test_v3_all_in_one --list-tags`.

`test_v3_all_in_one` is an aggregate target that compiles all test sources together (used by coverage).

## Current state

176/176 tests passing (ctest, verified 2026-07-01). No pre-existing failures (they were all in the removed mmap storage layer).

## Relationship to phobic

`../code/phobic/` is a standalone Python package with a pure C11 PHOBIC implementation. lapidary is the C++ research playground; phobic is the production Python artifact. Algorithm work happens in lapidary; ideas that prove out get ported to phobic if and when they're worth shipping.

## Coding standards

- **Naming**: classes `snake_case` (library convention), functions `snake_case`, constants `UPPER_SNAKE_CASE`, members `member_name_`.
- **Formatting**: 4-space indent, 100-char line limit.
- **Style**: RAII, `const` everywhere, `std::unique_ptr` over raw pointers.
- **Commits**: conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `perf:`, `chore:`).
