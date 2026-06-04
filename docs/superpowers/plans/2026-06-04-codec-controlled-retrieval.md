# Codec-Controlled Retrieval (SP2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the empirical "codec controls non-member output of ribbon retrieval" finding into proved theorems (the GF(2)-span threshold) plus a direction-safe frequency-analysis security result, validated by replicated experiments, written up as a theorem-grade note that becomes `towell2026codec`.

**Architecture:** This is a research plan, not a feature build. It adapts TDD: every theorem gets a *computational sanity-check* (a Catch2 test or analysis script that must hold if the claim is true) written and passing BEFORE the prose proof is accepted. Phase A establishes the math and a reusable GF(2) toolkit; Phase B runs replicated experiments with confidence intervals; Phase C writes the security model and the note. Spec of record: `docs/superpowers/specs/2026-06-04-codec-controlled-retrieval-design.md`.

**Tech Stack:** C++23 (header-only maph, Catch2 v3 tests, CMake benchmarks), Python (numpy/scipy) for analysis and the coincidence-oracle port, GF(2) linear algebra.

---

## Conventions (apply to every step)

- **No em-dashes in any file write** (a hook rejects them). Use commas, colons, periods, parentheses.
- **Commit trailer:** end every commit message with
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`
- **Build:** `cmake --build build -j` from repo root (configure once: `cmake -S . -B build -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=ON`).
- **Run one test tag:** `./build/tests/v3/test_v3_<name> "[tag]"`.
- **Theorem checks gate proofs:** a proof step is not "done" until its companion check step passes.
- **Notation:** `M` = codec width (bits); `V` = value alphabet, `K = |V|`; `class(v)` = M-bit patterns decoding to `v`; `alpha(v) = |class(v)|/2^M` (= `codespace_share`); `c(x)` = canonical codeword of the value stored at key `x`; `W = span_GF(2){ c(x) : x in S }`.

---

## File Structure

**New files:**
- `include/maph/detail/gf2.hpp`: reusable GF(2)^M linear algebra over `uint64_t` patterns (rank, span enumeration, membership, basis). One responsibility: finite-field-2 vector-space ops on M-bit patterns.
- `tests/v3/test_gf2.hpp` / registered test: unit tests for the GF(2) toolkit.
- `benchmarks/codec_experiment.hpp`: shared experiment harness (build encoded_retrieval, measure non-member distribution, TV/KL, GF(2) rank of stored patterns, multi-seed replication, normal-approx confidence intervals).
- `benchmarks/bench_codec_span.cpp`: E1 (TV vs rank(W) transition, replicated) and E3 (deviation vs N).
- `benchmarks/bench_freq_independence.cpp`: E2 (FreqDist indistinguishability with CIs).
- `analysis/coincidence_oracle.py`: E4, corrected and replicated coincidence-oracle study (ports `bernoulli/.../14_coincidence_oracle.py`, fixes the direction).
- `analysis/README.md`: how to run the Python analyses.
- `docs/codec_controlled_retrieval.md`: the theorem-grade note (T1 to T5, the security model, the ledger). Supersedes `docs/CODESPACE_NONMEMBERS.md`.

**Modified files:**
- `tests/v3/CMakeLists.txt`: register `test_gf2` and any new codec test source (mirror the existing `test_v3_prefix_codec` registration).
- `benchmarks/CMakeLists.txt`: register `bench_codec_span` and `bench_freq_independence` (mirror the `bench_codec_uniformity` registration).
- `tests/v3/test_prefix_codec.cpp`: add T1/T2/T3 span-and-uniformity checks (extends the existing non-member tests at lines 164 to 306).
- `docs/CODESPACE_NONMEMBERS.md`: add a header line pointing to the new note as its successor.
- `~/github/bijou/papers/`: drop the finished note (or a pointer) once C3 lands.

**Reference-only (read, do not modify unless noted):**
- `include/maph/retrieval/ribbon_retrieval.hpp` (the construction; `lookup`, `row_spec_for`, `query_row`, private `solution_`).
- `include/maph/codecs/prefix_codec.hpp` (`encode`, `decode`, `class_for`, `codespace_share`, `encode_random`, `from_frequencies`).
- `include/maph/retrieval/encoded_retrieval.hpp` (builder uses canonical `encode`).
- `benchmarks/bench_codec_uniformity.cpp` (existing single-seed sweep; pattern to extend).
- `/home/spinoza/github/bernoulli/src/bernoulli/experiments/14_coincidence_oracle.py` and `RESULTS_14.md` (E4 source with the inverted interpretation).

---

# Phase A: Math foundations (theorems + computational checks)

## Task A1: GF(2)^M linear-algebra toolkit

**Files:**
- Create: `include/maph/detail/gf2.hpp`
- Create: `tests/v3/test_gf2.cpp`
- Modify: `tests/v3/CMakeLists.txt`

- [ ] **Step 1: Write the failing tests** (`tests/v3/test_gf2.cpp`)

```cpp
#include <catch2/catch_test_macros.hpp>
#include <maph/detail/gf2.hpp>
#include <cstdint>
#include <vector>

using namespace maph::detail;

TEST_CASE("gf2 rank of independent patterns", "[gf2]") {
    // 0000, 0100, 1000 over M=4 are independent: rank 3.
    std::vector<uint64_t> v{0b0000, 0b0100, 0b1000};
    REQUIRE(gf2_rank(v) == 3);
}

TEST_CASE("gf2 rank ignores duplicates and dependent vectors", "[gf2]") {
    // 1100 = 1000 XOR 0100, so adding it does not raise the rank.
    std::vector<uint64_t> v{0b0000, 0b0100, 0b1000, 0b1100};
    REQUIRE(gf2_rank(v) == 3);
}

TEST_CASE("gf2 span enumeration", "[gf2]") {
    // span{0100, 1000} = {0000, 0100, 1000, 1100}, size 4.
    std::vector<uint64_t> basis = gf2_basis({0b0100, 0b1000});
    std::vector<uint64_t> span = gf2_span(basis);
    REQUIRE(span.size() == 4);
    REQUIRE(gf2_in_span(0b1100, basis));
    REQUIRE_FALSE(gf2_in_span(0b0010, basis));
}
```

- [ ] **Step 2: Run, verify it fails to compile** (header missing)

Run: `cmake --build build -j 2>&1 | head -20`
Expected: FAIL, `maph/detail/gf2.hpp: No such file`.

- [ ] **Step 3: Implement `gf2.hpp`**

```cpp
#pragma once
#include <cstdint>
#include <vector>
namespace maph::detail {

// Reduce `v` against a triangular basis; return remaining value (0 if dependent).
inline uint64_t gf2_reduce(uint64_t v, const std::vector<uint64_t>& basis) {
    for (uint64_t b : basis) {
        uint64_t high = b & (~b + 1); // not used; reduce by highest set bit of b
        (void)high;
    }
    // Standard reduction: basis kept so each element has a unique pivot (highest set bit).
    for (uint64_t b : basis) {
        uint64_t pivot = 1ULL << (63 - __builtin_clzll(b));
        if (v & pivot) v ^= b;
    }
    return v;
}

// Build a reduced basis (each element a distinct pivot bit) from patterns.
inline std::vector<uint64_t> gf2_basis(const std::vector<uint64_t>& patterns) {
    std::vector<uint64_t> basis;
    for (uint64_t p : patterns) {
        uint64_t r = p;
        for (uint64_t b : basis) {
            uint64_t pivot = 1ULL << (63 - __builtin_clzll(b));
            if (r & pivot) r ^= b;
        }
        if (r != 0) basis.push_back(r);
    }
    return basis;
}

inline size_t gf2_rank(const std::vector<uint64_t>& patterns) {
    return gf2_basis(patterns).size();
}

inline bool gf2_in_span(uint64_t v, const std::vector<uint64_t>& basis) {
    for (uint64_t b : basis) {
        uint64_t pivot = 1ULL << (63 - __builtin_clzll(b));
        if (v & pivot) v ^= b;
    }
    return v == 0;
}

// Enumerate the full span of a basis (2^rank elements). Caller ensures rank is small.
inline std::vector<uint64_t> gf2_span(const std::vector<uint64_t>& basis) {
    std::vector<uint64_t> span{0};
    for (uint64_t b : basis) {
        size_t n = span.size();
        for (size_t i = 0; i < n; ++i) span.push_back(span[i] ^ b);
    }
    return span;
}

} // namespace maph::detail
```

Note: `gf2_reduce`'s loop body is rewritten cleanly in the basis-reduction form; delete the dead `high` lines if they remain. Keep `gf2_basis` as the single source of pivoting logic.

- [ ] **Step 4: Run tests, verify pass**

Run: `cmake --build build -j && ./build/tests/v3/test_v3_gf2 "[gf2]"`
Expected: PASS, 3 test cases.

- [ ] **Step 5: Commit**

```bash
git add include/maph/detail/gf2.hpp tests/v3/test_gf2.cpp tests/v3/CMakeLists.txt
git commit -m "feat: GF(2)^M linear-algebra toolkit (rank, span, membership)

Reusable basis/rank/span over uint64 M-bit patterns. Backs the span-threshold
analysis for codec-controlled retrieval (T2 to T4).

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task A2: T1 + T2 (idealized uniformity on the stored-pattern span)

**Claim (T1+T2):** For a solvable ribbon instance, the set of values a non-member query can return equals `W = span{c(x)}`, and under the idealized incidence model (a near-uniform 64-bit band) the output is uniform on `W`, so `P(out = v) = |class(v) ∩ W| / |W|`.

**Files:**
- Modify: `tests/v3/test_prefix_codec.cpp` (add the span check)
- Modify: `docs/codec_controlled_retrieval.md` (proof; created in C2, stub it here)

- [ ] **Step 1: Write the failing check** (append to `tests/v3/test_prefix_codec.cpp`)

```cpp
TEST_CASE("non-member outputs land exactly in the stored-pattern span (T2)",
          "[prefix_codec][nonmember][span]") {
    // Store k=3 distinct canonical patterns; their GF(2) span has size 4.
    // Every non-member output's canonical pattern must lie in that span,
    // and (over many queries) every span element that maps to an alphabet
    // value must appear.
    auto keys = make_keys(2000);
    std::vector<V> values; values.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) values.push_back(static_cast<V>(i % 3)); // A,B,C
    prefix_codec<V, 4> cdc({{V::A, 2}, {V::B, 2}, {V::C, 2}}, V::D); // balanced length-2

    using Enc = encoded_retrieval<ribbon_retrieval<4>, prefix_codec<V, 4>>;
    auto built = Enc::builder(cdc).add_all(keys, values).build();
    REQUIRE(built.has_value());

    // Compute W from the stored canonical patterns A,B,C.
    std::vector<uint64_t> stored{ cdc.encode(V::A), cdc.encode(V::B), cdc.encode(V::C) };
    auto basis = maph::detail::gf2_basis(stored);

    // Every non-member's decoded value must re-encode into W.
    for (size_t i = 0; i < 5000; ++i) {
        V out = built->lookup("SPANCHK_" + std::to_string(i));
        uint64_t pat = cdc.encode(out);
        REQUIRE(maph::detail::gf2_in_span(pat, basis));
    }
}
```
(Add `#include <maph/detail/gf2.hpp>` to the test file.)

- [ ] **Step 2: Run, verify it passes** (this should already hold if the theory is right)

Run: `cmake --build build -j && ./build/tests/v3/test_v3_prefix_codec "[span]"`
Expected: PASS. If it FAILS, that is a real finding: the empirical span claim is wrong; stop and record it in the note before proceeding.

- [ ] **Step 3: Write the proof** in `docs/codec_controlled_retrieval.md` section "T1, T2"

Content to write (the actual proof, not a sketch):
- Set up `lookup(y) = a_y^T z` with `z` the m-by-M slot matrix, `a_y` the 64-bit band indicator. Show `lookup(y) in R(z)` (row space).
- Show `c(x) = a_x^T z` so `W = span{c(x)} subset R(z)`.
- Argue the reverse for a full-rank solvable instance: `R(z) = W` because the solved `z` lies in the row space generated by the constraints (back-substitution introduces no pattern outside `span{c(x)}` once free slots that no query reaches are excluded; the queries only ever XOR slots inside occupied bands). State precisely the genericity condition under which equality holds, and note the computational check (Step 1) confirms it on instances.
- T1: under a uniform `a_y`, `a_y^T z` is uniform on `R(z)`; conclude `P(out=v) = |class(v) ∩ W|/|W|`.

- [ ] **Step 4: Cross-check the formula numerically** (extend the same test)

Add to the Step-1 test: for the k=3 case, compute predicted `P(out=v) = |class(v) ∩ W| / |W|` using `gf2_span(basis)` and `cdc.decode`, then compare to the observed non-member frequencies over 30000 queries with tolerance 0.03. Expected: PASS (matches the `{0000,0100,1000,1100}` worked example: 1/4 each).

- [ ] **Step 5: Commit**

```bash
git add tests/v3/test_prefix_codec.cpp docs/codec_controlled_retrieval.md
git commit -m "feat: T2 span check + T1/T2 proof (non-member output uniform on stored span)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task A3: T3 (frequency independence)

**Claim (T3):** `W` depends only on the *set* of stored canonical patterns, not their multiplicities. So the non-member output distribution is invariant to storage frequency given fixed support.

**Files:**
- Modify: `tests/v3/test_prefix_codec.cpp`
- Modify: `docs/codec_controlled_retrieval.md`

- [ ] **Step 1: Strengthen the existing contrastive test into a T3 assertion**

The existing test `non-member distribution: same codec, different storage frequencies` (lines 230 to 306) already builds two structures with the same support and different frequencies. Add: compute `W` from the shared support `{A,B,C}` once, assert both structures' non-member outputs lie in that same `W`, and assert the two observed distributions agree within 2 standard errors (not just the existing 0.05 slack). This makes the test an explicit independence check.

```cpp
// after fa, fb are measured:
std::vector<uint64_t> stored{ cdc.encode(V::A), cdc.encode(V::B), cdc.encode(V::C) };
auto basis = maph::detail::gf2_basis(stored);
for (size_t i = 0; i < 3; ++i) {
    // |fa[i]-fb[i]| should be within ~2*sqrt(2*p(1-p)/N), N=30000.
    double p = 0.25; double se = std::sqrt(2.0 * p * (1 - p) / 30000.0);
    REQUIRE(std::abs(fa[i] - fb[i]) < 4.0 * se);
}
```

- [ ] **Step 2: Run, verify pass**

Run: `cmake --build build -j && ./build/tests/v3/test_v3_prefix_codec "[contrastive]"`
Expected: PASS.

- [ ] **Step 3: Write the T3 proof** in the note: `W = span{c(x)}` is a function of the *set* `{c(x) : x in S}`; multiplicities do not enter. Therefore the Step-A2 distribution formula is frequency-invariant. This is the security lemma used by Phase C.

- [ ] **Step 4: Commit**

```bash
git add tests/v3/test_prefix_codec.cpp docs/codec_controlled_retrieval.md
git commit -m "feat: T3 frequency-independence check + proof

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task A4: T4 (the sharp codec-control threshold)

**Claim (T4):** `P(out=v) = alpha(v)` for all `v` (full codec control) iff `W` is transversal to the codec's class partition. For a balanced linear codec (classes = cosets of a homophone subspace `C`, `dim C = M - log2 K`), this reduces to: the projection of `W` onto the value-quotient is the whole quotient. Below the threshold the transition is sharp (some classes get zero mass).

**Files:**
- Create: nothing new (uses gf2.hpp)
- Modify: `tests/v3/test_prefix_codec.cpp`, `docs/codec_controlled_retrieval.md`

- [ ] **Step 1: Write the threshold-transition check**

For a balanced M=4, K=4 codec, sweep the stored support over sizes that realize span ranks 1,2,3 and assert: predicted `P(out=v) = |class(v) ∩ W|/|W|` equals `alpha(v)=1/4` for ALL v exactly when `gf2_rank(stored) == 2` (because the quotient is 2-dimensional: K=4 values, log2 K = 2), and misses at least one class when rank < 2. Use `gf2_span` + `decode` to compute the predicted per-value mass; assert the sharp flip.

```cpp
TEST_CASE("codec control holds iff span covers the value-quotient (T4)",
          "[prefix_codec][threshold]") {
    prefix_codec<V, 4> cdc({{V::A, 2}, {V::B, 2}, {V::C, 2}, {V::D, 2}}, V::A);
    auto predicted_mass = [&](const std::vector<uint64_t>& stored) {
        auto basis = maph::detail::gf2_basis(stored);
        auto span  = maph::detail::gf2_span(basis);
        std::array<int,4> hit{}; for (uint64_t p : span) hit[(int)cdc.decode(p)]++;
        std::array<double,4> q{}; for (int i=0;i<4;++i) q[i]=double(hit[i])/span.size();
        return q;
    };
    // rank 1: span {0000, x}; misses >= 2 classes.
    auto q1 = predicted_mass({cdc.encode(V::A), cdc.encode(V::B)}); // 0000,0100 -> rank? compute
    // rank 2: must give 1/4 to all four.
    auto q2 = predicted_mass({cdc.encode(V::A), cdc.encode(V::B), cdc.encode(V::C)});
    bool full2 = true; for (double x : q2) full2 = full2 && std::abs(x - 0.25) < 1e-9;
    REQUIRE(full2);
    int zeros1 = 0; for (double x : q1) if (x == 0.0) ++zeros1;
    REQUIRE(zeros1 >= 1); // below-threshold misses classes
}
```
(Verify the exact canonical patterns and ranks for this codec while writing; adjust the stored sets so one realizes rank 1-or-2 below threshold and one realizes the full quotient. The point is the sharp flip, asserted exactly via gf2.)

- [ ] **Step 2: Run, verify pass**; adjust stored sets until the rank/threshold mapping is exact.

Run: `./build/tests/v3/test_v3_prefix_codec "[threshold]"`
Expected: PASS.

- [ ] **Step 3: Prove T4 in the note.** State the transversality condition precisely. For the balanced linear codec, prove: classes are cosets of `C = {patterns with codeword-bits zero}`; `|class(v) ∩ W|/|W| = alpha(v)` for all `v` iff the quotient map `W -> {0,1}^M / C` is surjective, iff `dim(W + C) = M`, iff `rank` of the stored patterns modulo `C` equals `log2 K`. Prove sharpness: if the quotient image is a proper subspace, the missed cosets get exactly zero mass. Connect to the `{0000,0100,1000,1100}` worked example in `CODESPACE_NONMEMBERS.md`. For skewed (variable-length) codecs, state what generalizes and what is left open (cite spec section 8).

- [ ] **Step 4: Commit**

```bash
git add tests/v3/test_prefix_codec.cpp docs/codec_controlled_retrieval.md
git commit -m "feat: T4 sharp threshold check + transversality proof

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task A5: T5 (real-incidence deviation)

**Claim (T5):** The real 64-bit band `a_y` is near-uniform but not uniform; bound or characterize `TV(real non-member output, uniform on W)`.

**Files:**
- Modify: `docs/codec_controlled_retrieval.md` (analysis)
- Uses `benchmarks/bench_codec_span.cpp` (built in B2/B4) for the empirical side

- [ ] **Step 1: Decide the deliverable.** Attempt a bound: argue that because `coeffs` is a near-uniform 64-bit odd word and the band covers 64 distinct slots whose solution entries are (empirically) near-independent, `a_y^T z` is within `delta(w, mixing)` of uniform on `W`. If a clean bound resists (likely), the deliverable is the *empirical* characterization from E3 (Task B4) plus a big-O statement. Record the choice in the note's T5 section with an explicit "proved bound" vs "empirical characterization" label (per spec section 3, T5 is `[characterize]`).

- [ ] **Step 2: Write the T5 section** referencing the E3 numbers (filled in after B4 runs). State the observed deviation vs N and M, and that it explains the historical `|err| < 3%` at N=30K.

- [ ] **Step 3: Commit** (may be combined with B4's commit since it depends on E3 data).

```bash
git add docs/codec_controlled_retrieval.md
git commit -m "docs: T5 real-incidence deviation (characterization)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

# Phase B: Experiments (replicated, with confidence intervals)

## Task B1: Shared experiment harness with replication + CIs

**Files:**
- Create: `benchmarks/codec_experiment.hpp`

- [ ] **Step 1: Write the harness header.** Provide:
  - `struct sample_stats { double mean, lo, hi; };` and `sample_stats mean_ci(const std::vector<double>& xs, double z=1.96);` (normal-approx CI).
  - `template <unsigned M, typename V> double measure_tv_to_codespace(const prefix_codec<V,M>& codec, const std::vector<std::string>& keys, const std::vector<V>& stored, size_t n_queries, uint64_t query_seed);` building `encoded_retrieval<ribbon_retrieval<M>, prefix_codec<V,M>>`, querying `n_queries` non-members (seeded), returning TV to `codespace_share`. Reuse the build/measure logic from `bench_codec_uniformity.cpp:90-148`.
  - `size_t stored_rank(const prefix_codec<...>& codec, const std::vector<V>& stored)` using `gf2_basis` on the distinct `encode(v)` patterns.
  - A `replicate(...)` helper that runs a measurement across `R` build-seeds and returns `sample_stats` of the metric.

- [ ] **Step 2: Build to verify it compiles** (a throwaway TU including it, or first use in B2).

Run: `cmake --build build -j`
Expected: PASS once B2 includes it.

- [ ] **Step 3: Commit** (with B2, since the header has no standalone target).

---

## Task B2: E1 (TV vs rank(W) transition) and the span x-axis

**Files:**
- Create: `benchmarks/bench_codec_span.cpp`
- Modify: `benchmarks/CMakeLists.txt`

- [ ] **Step 1: Write the benchmark.** For each `(M, codec)` in {balanced M=4 K=4, balanced M=8 K=8, skewed M=4}, sweep stored support to realize each achievable `rank(W)`; for each rank run `R=20` build-seeds and report `rank, mean_TV, ci_lo, ci_hi`. Output CSV to stdout. Mirror argument parsing and printing from `bench_codec_uniformity.cpp`.

- [ ] **Step 2: Register the target** in `benchmarks/CMakeLists.txt` mirroring `bench_codec_uniformity`.

- [ ] **Step 3: Build and run**

Run: `cmake --build build -j && ./build/benchmarks/bench_codec_span > /tmp/e1.csv && column -t -s, /tmp/e1.csv | head -40`
Expected: TV high (around 0.5) below the threshold rank, TV near 0 (CI upper bound under ~0.02) at and above the threshold rank, with the flip at `rank == log2 K`.

- [ ] **Step 4: Acceptance check.** Assert (by eye and a small `awk`/python one-liner) that the sharp transition occurs at the predicted rank for every codec. Copy the CSV to `~/github/bijou/benchmarks/codec_span/` with a `results.md`.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/codec_experiment.hpp benchmarks/bench_codec_span.cpp benchmarks/CMakeLists.txt
git commit -m "feat: E1 span-threshold benchmark (TV vs rank(W), replicated with CIs)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task B3: E2 (FreqDist indistinguishability)

**Files:**
- Create: `benchmarks/bench_freq_independence.cpp`
- Modify: `benchmarks/CMakeLists.txt`

- [ ] **Step 1: Implement the FreqDist experiment.** Fix support `{A,B,C}` and a codec. Define several storage-frequency profiles (uniform, 99/0.5/0.5, 50/25/25, 90/5/5). For each pair of profiles, build (R=20 seeds each), measure non-member distributions, and report the empirical distinguishing advantage `Adv = TV(dist_p0, dist_p1)` with a CI. Above the span threshold, `Adv` should be statistically indistinguishable from 0 (CI upper bound below ~2 standard errors of the query estimate).

- [ ] **Step 2: Register + build + run**

Run: `cmake --build build -j && ./build/benchmarks/bench_freq_independence`
Expected: every above-threshold profile pair reports `Adv` CI overlapping 0; the table demonstrates the independence claim quantitatively.

- [ ] **Step 3: Acceptance + archive** results to `~/github/bijou/benchmarks/freq_independence/results.md`.

- [ ] **Step 4: Commit**

```bash
git add benchmarks/bench_freq_independence.cpp benchmarks/CMakeLists.txt
git commit -m "feat: E2 FreqDist indistinguishability benchmark (Adv approx 0 with CIs)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task B4: E3 (real-incidence deviation vs scale)

**Files:**
- Modify: `benchmarks/bench_codec_span.cpp` (add a `--mode=scale` path) or add a small second target.

- [ ] **Step 1: Add the scale sweep.** For a fixed above-threshold codec, measure `TV(out, uniform-on-W)` (equivalently TV to codespace shares, since above threshold they coincide) for `N in {1e4, 1e5, 1e6, 1e7}`, R=10 seeds, with CIs. (10M uses the ribbon epsilon auto-scale already in `ribbon_retrieval::builder::build`.)

- [ ] **Step 2: Run (10M is slow; allow minutes)**

Run: `./build/benchmarks/bench_codec_span --mode=scale --queries=200000`
Expected: TV small at all N (consistent with the historical <3% at 30K), characterizing the T5 deviation. Record the table.

- [ ] **Step 3: Feed numbers into Task A5 Step 2** (the T5 note section) and archive to `~/github/bijou/benchmarks/scale/results.md`.

- [ ] **Step 4: Commit**

```bash
git add benchmarks/bench_codec_span.cpp docs/codec_controlled_retrieval.md
git commit -m "feat: E3 deviation-vs-scale sweep; fills T5 characterization

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task B5: E4 (corrected coincidence oracle) and reconciliation

**Files:**
- Create: `analysis/coincidence_oracle.py`, `analysis/README.md`
- Read: `/home/spinoza/github/bernoulli/src/bernoulli/experiments/14_coincidence_oracle.py`, `RESULTS_14.md`

- [ ] **Step 1: Read the bernoulli source** and identify the inverted interpretation (the writeup claims uniform defends better; the formula `acc(t) = 1 - 0.5*sum_v alpha(v)^t` makes higher accuracy worse defense, so concentrated/Huffman defends better).

- [ ] **Step 2: Write `analysis/coincidence_oracle.py`** that (a) recomputes `acc(t)` for uniform vs Huffman vs intermediate codecs over `t = 1..8`, (b) runs a Monte Carlo coincidence-oracle attack to confirm the closed form (replicated, with CIs), (c) prints a table with the CORRECT reading: concentrated minimizes attacker accuracy.

- [ ] **Step 3: Run**

Run: `python analysis/coincidence_oracle.py`
Expected: closed form matches Monte Carlo within CI; Huffman/concentrated has the lowest attacker accuracy at every `t >= 2`. Direction is correct.

- [ ] **Step 4: Write the reconciliation** in the note (security section): frequency analysis is defeated by independence (any above-threshold codec; residual leakage pulls toward flat); the coincidence oracle is defeated by concentration. No single optimal codec; this is the linear-retrieval instance of the cipher-maps (TV, L) frontier. Flag in the note that `bernoulli/.../RESULTS_14.md` has the inverted reading and should be corrected (or open an issue/PR there as a follow-up; do not silently edit bernoulli in this plan).

- [ ] **Step 5: Commit**

```bash
git add analysis/coincidence_oracle.py analysis/README.md docs/codec_controlled_retrieval.md
git commit -m "feat: E4 corrected coincidence oracle + freq-analysis reconciliation

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

- [ ] **Step 6 (optional): E5 Le Cam tightness.** Add a Bayes vs logistic vs 1-NN distinguisher for FreqDist to `coincidence_oracle.py` or a sibling script; confirm Bayes meets the Le Cam upper bound within sampling noise. Mark optional per the spec.

---

# Phase C: Security model and the note

## Task C1: Write the FreqDist security model into the note

**Files:**
- Modify: `docs/codec_controlled_retrieval.md`

- [ ] **Step 1: Write section 4** (security): the `FreqDist` game (spec section 4.1), the idealized `Adv = 0` from T3, the real `Adv <= 2*TV` from T5/E3, and the explicit statement that this is an indistinguishability result (not comparative), which is why it is immune to the section-10.6 inversion. Reference the E2 numbers.

- [ ] **Step 2: Self-check** that every claim in section 4 points to a theorem (T3/T5) or an experiment (E2/E3/E4). No claim left unsupported.

- [ ] **Step 3: Commit**

```bash
git add docs/codec_controlled_retrieval.md
git commit -m "docs: FreqDist security model (independence-framed frequency-analysis resistance)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task C2: Assemble the theorem-grade note

**Files:**
- Modify: `docs/codec_controlled_retrieval.md`
- Modify: `docs/CODESPACE_NONMEMBERS.md` (add successor pointer)

- [ ] **Step 1: Integrate** T1 to T5, the security model, the cite/differentiate ledger (spec section 1.2), and the experiment tables (E1 to E4) into one self-contained note. Lead with B/C novelty; cite A (singular_hash_map, cipher-maps) as baseline.

- [ ] **Step 2: Add a one-line successor pointer** to the top of `docs/CODESPACE_NONMEMBERS.md`: "Superseded by `docs/codec_controlled_retrieval.md` (theorem-grade)."

- [ ] **Step 3: Build everything + run the full test suite** to confirm nothing regressed.

Run: `cmake --build build -j && ctest --test-dir build --output-on-failure`
Expected: all tests pass (including the new `[gf2]`, `[span]`, `[threshold]` cases).

- [ ] **Step 4: Commit**

```bash
git add docs/codec_controlled_retrieval.md docs/CODESPACE_NONMEMBERS.md
git commit -m "docs: assemble theorem-grade codec-controlled-retrieval note (towell2026codec substance)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Task C3: Land the note in bijou and close out

**Files:**
- Create: `~/github/bijou/papers/codec-controlled-retrieval/note.md` (copy or pointer)
- Modify: `~/github/bijou/ROADMAP.md`

- [ ] **Step 1: Copy** the finished note into `~/github/bijou/papers/codec-controlled-retrieval/` (the construction-note home; the paper itself is SP3 in trapdoor-computing). Add a README linking back to the maph source of record.

- [ ] **Step 2: Update** `~/github/bijou/ROADMAP.md`: mark the codec result as "construction + experiments done; SP3 (paper) next."

- [ ] **Step 3: Commit in bijou**

```bash
git -C ~/github/bijou add -A
git -C ~/github/bijou commit -m "papers: land codec-controlled-retrieval construction note

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

- [ ] **Step 4: Report** SP2 done: list commit SHAs, the E1 to E4 result tables, and the two research bets resolved (T4 threshold proved; T5 characterized). Hand off to SP3 (paper) as a separate effort.

---

## Self-Review (filled by plan author)

**Spec coverage:** T1 to T5 -> A2/A3/A4/A5; security model -> C1 + A3; E1 to E4 -> B2/B3/B4/B5; E5 -> B5 Step 6 (optional); the note/deliverable -> C2; bijou landing -> C3; deferred randomized encoding -> explicitly out (spec section 7), not in this plan. Covered.

**Placeholder scan:** the proof steps (A2.3, A4.3) specify the actual proof content and the gating check, not "prove it." The experiment steps give exact files, the metric, the seed-count, and the pass criterion. The one genuine research bet (T4's exact constant, T5's bound) is labeled as such per spec, with a computational gate.

**Type consistency:** `gf2_basis`/`gf2_span`/`gf2_in_span`/`gf2_rank` signatures are used identically in A1, A2, A4, B1. `measure_tv_to_codespace`, `stored_rank`, `mean_ci` are defined in B1 and consumed in B2/B3/B4. `prefix_codec::encode/decode/class_for/codespace_share` match the real header.

**Known soft spots to resolve during execution:** confirm exact canonical patterns/ranks for each codec in A4 Step 1 (adjust stored sets so the rank-to-threshold mapping is exact); confirm the benchmark and test CMake registration patterns by reading the two CMakeLists before adding targets.
