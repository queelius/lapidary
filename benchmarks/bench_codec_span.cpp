/**
 * @file bench_codec_span.cpp
 * @brief E1: the span-threshold experiment.
 *
 * The headline result (T4) is that for
 *   encoded_retrieval<ribbon_retrieval<M>, prefix_codec<V, M>>,
 * full codec control of the non-member output distribution holds iff the
 * GF(2) rank of the stored canonical patterns reaches log2(K), where K is
 * the number of codec values. bench_codec_uniformity sweeps storage
 * diversity by k_distinct without replication and reports TV against
 * k_distinct rather than the true rank.
 *
 * This benchmark fixes that. For each codec configuration it sweeps the
 * stored-value support to realize each achievable GF(2) rank, and at each
 * rank runs R replications across build seeds, reporting
 *   config, k_distinct, rank, mean_tv, ci_lo, ci_hi
 * as CSV to stdout. The prediction: mean_tv is high (well above 0.1,
 * typically near 0.5) for rank < log2 K and drops to near zero exactly at
 * rank == log2 K.
 *
 * Usage:
 *   bench_codec_span                                  # default sweep
 *   bench_codec_span --reps=20 --keys=5000 --queries=50000
 *
 * stdout is pure CSV (redirect freely); a short human-readable note goes
 * to stderr.
 */

#include "bench_harness.hpp"
#include "codec_experiment.hpp"

#include <maph/codecs/prefix_codec.hpp>

#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace maph;
using namespace maph::bench;

namespace {

// 16-value alphabet, matching bench_codec_uniformity. Codec width M is chosen
// per configuration (up to 8 here).
enum class V : uint8_t {
    V0 = 0, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15
};

// Random 16-byte member keys, deterministic given the seed. Deduped.
// (Mirrors gen_keys from bench_codec_uniformity.)
std::vector<std::string> gen_keys(size_t n, uint64_t seed = 42) {
    std::vector<std::string> out;
    out.reserve(n);
    std::mt19937_64 rng{seed};
    std::uniform_int_distribution<int> b(0, 255);
    for (size_t i = 0; i < n; ++i) {
        std::string k(16, '\0');
        for (auto& c : k) c = char(b(rng));
        out.push_back(std::move(k));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Storage with exactly k distinct values, value V(i % k) on row i. The realized
// GF(2) rank of the canonical patterns is reported separately (typically k-1).
std::vector<V> storage_uniform_k_values(size_t n, size_t k) {
    std::vector<V> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.push_back(V(i % k));
    return out;
}

// One configuration: a labelled codec plus the list of distinct-value counts
// to sweep. log2_k is the rank threshold for codec control (or -1 if the
// configuration has no clean threshold, e.g. the skewed codec).
struct config {
    std::string label;
    unsigned M;
    std::vector<std::pair<V, unsigned>> code_lengths;
    std::vector<V> alphabet;
    std::vector<size_t> k_sweep;
    int log2_k;  // expected rank at codec control; -1 = no clean threshold
};

// Run all (k) draws for one configuration and emit CSV rows. Templated on M
// because prefix_codec and ribbon_retrieval are width-parameterized.
template <unsigned M>
void run_config(const config& cfg,
                const std::vector<std::string>& keys,
                size_t n_reps,
                size_t n_queries) {
    prefix_codec<V, M> codec(cfg.code_lengths, V::V0);
    std::span<const V> alphabet{cfg.alphabet};

    for (size_t k : cfg.k_sweep) {
        auto stored = storage_uniform_k_values(keys.size(), k);
        size_t rank = stored_rank<M>(codec, stored);

        // Each replication uses a distinct build seed (so the ribbon's
        // internal randomness differs) and a fixed non-member query stream.
        auto trial = [&](uint64_t rep) -> double {
            uint64_t build_seed = 0x9E3779B97F4A7C15ULL * (rep + 1);
            uint64_t query_seed = 0xD1B54A32D192ED03ULL;  // shared across reps
            return measure_tv_to_codespace<M>(
                codec, keys, stored, alphabet, n_queries, build_seed, query_seed);
        };
        sample_stats s = replicate(n_reps, trial);

        std::cout << cfg.label << ',' << k << ',' << rank << ','
                  << s.mean << ',' << s.lo << ',' << s.hi << '\n';
        std::cout.flush();
    }
}

}  // namespace

int main(int argc, char** argv) {
    cli_args args(argc, argv);
    size_t n_reps = args.get_size("reps", 20);
    size_t n_keys = args.get_size("keys", 5'000);
    size_t n_queries = args.get_size("queries", 50'000);

    std::cerr << "bench_codec_span (E1: span-threshold)\n"
              << "  member keys per config: " << n_keys << "\n"
              << "  non-member queries per draw: " << n_queries << "\n"
              << "  replications per rank: " << n_reps << "\n"
              << "  prediction: TV ~ 0.5 below rank == log2 K, ~ 0 at threshold\n\n";

    auto keys = gen_keys(n_keys);

    // CSV header to stdout (kept pure for redirection).
    std::cout << "config,k_distinct,rank,mean_tv,ci_lo,ci_hi\n";
    std::cout.flush();

    // ── Config 1: balanced M=4, K=4. Length-2 codewords for V0..V3. ───────
    // Canonical patterns {0, 4, 8, 12}; achievable ranks 0,1,2 at k=1,2,3
    // and rank 2 again at k=4 (12 = 4 XOR 8). Threshold at rank 2 = log2 4.
    {
        config cfg{
            "balanced_M4_K4",
            4,
            {{V::V0, 2}, {V::V1, 2}, {V::V2, 2}, {V::V3, 2}},
            {V::V0, V::V1, V::V2, V::V3},
            {1, 2, 3, 4},
            2};
        run_config<4>(cfg, keys, n_reps, n_queries);
    }

    // ── Config 2: balanced M=8, K=8. Length-3 codewords for V0..V7. ───────
    // Distinct counts {1,2,4,8} realize ranks 0,1,2,3. Threshold at
    // rank 3 = log2 8.
    {
        config cfg{
            "balanced_M8_K8",
            8,
            {{V::V0, 3}, {V::V1, 3}, {V::V2, 3}, {V::V3, 3},
             {V::V4, 3}, {V::V5, 3}, {V::V6, 3}, {V::V7, 3}},
            {V::V0, V::V1, V::V2, V::V3, V::V4, V::V5, V::V6, V::V7},
            {1, 2, 4, 8},
            3};
        run_config<8>(cfg, keys, n_reps, n_queries);
    }

    // ── Config 3: skewed M=4 codec, lengths {V0:1, V1:2, V2:2}. ───────────
    // Shares 1/2, 1/4, 1/4. No clean power-of-two K, so the threshold is
    // subtler; we just report the curve across k = 1,2,3.
    {
        config cfg{
            "skewed_M4",
            4,
            {{V::V0, 1}, {V::V1, 2}, {V::V2, 2}},
            {V::V0, V::V1, V::V2},
            {1, 2, 3},
            -1};
        run_config<4>(cfg, keys, n_reps, n_queries);
    }

    return 0;
}
