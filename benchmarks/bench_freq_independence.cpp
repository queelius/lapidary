/**
 * @file bench_freq_independence.cpp
 * @brief E2: FreqDist indistinguishability (frequency independence) benchmark.
 *
 * The headline security claim (T3 + the FreqDist game) is FREQUENCY
 * INDEPENDENCE: for encoded_retrieval<ribbon_retrieval<M>, prefix_codec<V, M>>
 * ABOVE the span threshold, the non-member output distribution depends only on
 * the value SUPPORT and the codec, NOT on the storage frequencies. An adversary
 * that builds two structures with the SAME support but DIFFERENT storage
 * frequencies cannot distinguish them by querying non-members: the advantage
 *   Adv = TV(dist(p0 build), dist(p1 build))
 * is ~ 0 above the threshold.
 *
 * This benchmark demonstrates that quantitatively, with replication and CIs,
 * and against a NOISE-FLOOR BASELINE. The baseline is the SAME-profile
 * cross-seed Adv: build one profile with two different seeds and TV their
 * non-member distributions. That captures the irreducible sampling + per-build
 * (T5) noise. The scientific claim is that the CROSS-profile Adv is
 * statistically indistinguishable from this SAME-profile floor: different
 * frequencies add no distinguishing signal beyond build noise.
 *
 * Setup (ABOVE the span threshold so codec control holds): codec is the
 * prefix_codec<V, 4> with lengths {V0:1, V1:2, V2:2} default V3 (the codec the
 * A3 contrastive test validated). Codespace shares 0.5 / 0.25 / 0.25. The
 * support is {V0, V1, V2}; all three values appear in every profile, so the
 * GF(2) rank of the stored canonical patterns reaches log2(K) for the support
 * (rank 2 over the three classes) and full codec control holds.
 *
 * Profiles over the SAME support {V0, V1, V2}:
 *   uniform : ~33 / 33 / 33
 *   skew_a  :  99 / 0.5 / 0.5
 *   mid     :  50 / 25 / 25
 *   skew_b  :  90 / 5 / 5
 *
 * Usage:
 *   bench_freq_independence                                  # defaults
 *   bench_freq_independence --reps=20 --keys=5000 --queries=50000
 *
 * stdout is pure CSV (redirect freely); a short human-readable note goes to
 * stderr.
 *
 * 4-space indent, 100-char lines, no Catch2, no em-dashes.
 */

#include "bench_harness.hpp"
#include "codec_experiment.hpp"

#include <lapidary/codecs/prefix_codec.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace lapidary;
using namespace lapidary::bench;

namespace {

// 16-value alphabet, matching the sibling codec benchmarks. The codec width M
// is 4 here; the support is the first three values {V0, V1, V2}.
enum class V : uint8_t {
    V0 = 0, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15
};

// Random 16-byte member keys, deterministic given the seed. Deduped.
// (Mirrors gen_keys from the sibling codec benchmarks.)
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

// A storage-frequency profile over the support {V0, V1, V2}: a label plus the
// target probability of each support value. The three probabilities should sum
// to 1 (they are renormalized defensively below).
struct profile {
    std::string label;
    std::array<double, 3> p;  // target P(V0), P(V1), P(V2)
};

// The fixed support the codec was designed for. All profiles draw from exactly
// these three values, so the support is identical across profiles.
const std::array<V, 3> SUPPORT = {V::V0, V::V1, V::V2};

// Realize a profile as a vector<V> of length n. Deterministic given build_seed.
//
// Mechanism: each of the n rows is sampled i.i.d. from the (renormalized)
// target distribution using an mt19937_64 keyed by build_seed. To guarantee the
// support is truly identical across profiles (every value present even at
// 0.5%), the first FLOOR_PER_VALUE rows are pinned to one each of V0, V1, V2 in
// turn; the remaining rows are sampled. With FLOOR_PER_VALUE >= 2 every support
// value gets at least two keys regardless of its target probability, so its
// canonical pattern is stored and contributes to the GF(2) rank.
std::vector<V> realize_profile(const profile& prof, size_t n, uint64_t build_seed) {
    constexpr size_t FLOOR_PER_VALUE = 2;
    std::vector<V> out;
    out.reserve(n);

    // Pin a small floor of each support value first.
    for (size_t f = 0; f < FLOOR_PER_VALUE; ++f) {
        for (V v : SUPPORT) {
            if (out.size() < n) out.push_back(v);
        }
    }

    // Renormalize the target probabilities defensively.
    double sum = prof.p[0] + prof.p[1] + prof.p[2];
    if (sum <= 0.0) sum = 1.0;
    std::array<double, 3> cdf{
        prof.p[0] / sum,
        (prof.p[0] + prof.p[1]) / sum,
        1.0};

    // Sample the remaining rows i.i.d. from the target distribution. The RNG is
    // keyed by build_seed so two different build seeds give two different (but
    // reproducible) storage realizations of the SAME target frequencies, which
    // is exactly what the same-profile noise-floor baseline needs.
    std::mt19937_64 rng{build_seed};
    std::uniform_real_distribution<double> u(0.0, 1.0);
    while (out.size() < n) {
        double r = u(rng);
        if (r < cdf[0]) out.push_back(SUPPORT[0]);
        else if (r < cdf[1]) out.push_back(SUPPORT[1]);
        else out.push_back(SUPPORT[2]);
    }
    return out;
}

// Distinct build seeds derived from a replication index and a stream tag. The
// tag separates the two builds in a pair (e.g. profile-a vs profile-b, or the
// two seeds of a same-profile baseline) so they never collide.
uint64_t build_seed_for(uint64_t rep, uint64_t stream_tag) {
    // splitmix-style mix of (rep, stream_tag); any stable injective-ish map is
    // fine, we only need distinct, well-spread seeds.
    uint64_t z = (rep + 1) * 0x9E3779B97F4A7C15ULL;
    z ^= stream_tag * 0xD1B54A32D192ED03ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Stream tags. Two distinct builds within a pair must use different tags; the
// non-member query stream is shared (a single fixed query_seed) so the two
// distributions are measured on the SAME non-member keys.
constexpr uint64_t STREAM_A = 0x1111111111111111ULL;
constexpr uint64_t STREAM_B = 0x2222222222222222ULL;
constexpr uint64_t QUERY_SEED = 0xD1B54A32D192ED03ULL;

// Run R paired replications and report mean_ci of the per-rep advantage.
//
//   prof_a, prof_b : the two profiles to contrast (equal for the baseline).
//
// For rep r: build prof_a with seed (r, STREAM_A) and prof_b with seed
// (r, STREAM_B) -- always DIFFERENT seeds, so the same-profile baseline
// genuinely measures cross-seed build noise rather than a trivial zero. Measure
// each non-member distribution on the shared query stream and TV them.
sample_stats paired_adv(const prefix_codec<V, 4>& codec,
                        const std::vector<std::string>& keys,
                        std::span<const V> alphabet,
                        const profile& prof_a,
                        const profile& prof_b,
                        size_t n_reps,
                        size_t n_queries) {
    auto trial = [&](uint64_t rep) -> double {
        uint64_t seed_a = build_seed_for(rep, STREAM_A);
        uint64_t seed_b = build_seed_for(rep, STREAM_B);

        std::vector<V> stored_a = realize_profile(prof_a, keys.size(), seed_a);
        std::vector<V> stored_b = realize_profile(prof_b, keys.size(), seed_b);

        std::vector<double> dist_a = measure_nonmember_dist<4>(
            codec, keys, stored_a, alphabet, n_queries, seed_a, QUERY_SEED);
        std::vector<double> dist_b = measure_nonmember_dist<4>(
            codec, keys, stored_b, alphabet, n_queries, seed_b, QUERY_SEED);

        if (dist_a.empty() || dist_b.empty()) {
            return -1.0;  // sentinel: a build failed, skip this draw
        }
        return total_variation_distance(dist_a, dist_b);
    };
    return replicate(n_reps, trial);
}

void emit_row(const std::string& comparison,
              const std::string& profile_a,
              const std::string& profile_b,
              const sample_stats& s) {
    std::cout << comparison << ',' << profile_a << ',' << profile_b << ','
              << s.mean << ',' << s.lo << ',' << s.hi << '\n';
    std::cout.flush();
}

}  // namespace

int main(int argc, char** argv) {
    cli_args args(argc, argv);
    size_t n_reps = args.get_size("reps", 20);
    size_t n_keys = args.get_size("keys", 5'000);
    size_t n_queries = args.get_size("queries", 50'000);

    std::cerr << "bench_freq_independence (E2: FreqDist indistinguishability)\n"
              << "  codec: prefix_codec<V,4> lengths {V0:1, V1:2, V2:2} default V3\n"
              << "  support {V0,V1,V2}, codespace shares 0.5 / 0.25 / 0.25 (above threshold)\n"
              << "  member keys per build: " << n_keys << "\n"
              << "  non-member queries per build: " << n_queries << "\n"
              << "  paired replications: " << n_reps << "\n"
              << "  baseline = same-profile cross-seed Adv (build noise floor)\n"
              << "  claim: cross-profile Adv ~ baseline floor (frequency independence)\n\n";

    auto keys = gen_keys(n_keys);

    // The codec the A3 contrastive test validated: complete code (Kraft = 1),
    // shares 0.5 / 0.25 / 0.25 over the support {V0, V1, V2}, default V3.
    prefix_codec<V, 4> codec({{V::V0, 1}, {V::V1, 2}, {V::V2, 2}}, V::V3);
    std::array<V, 3> alphabet_arr = {V::V0, V::V1, V::V2};
    std::span<const V> alphabet{alphabet_arr};

    // Profiles over the SAME support.
    std::vector<profile> profiles = {
        {"uniform", {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}},
        {"skew_a",  {0.99, 0.005, 0.005}},
        {"mid",     {0.50, 0.25, 0.25}},
        {"skew_b",  {0.90, 0.05, 0.05}},
    };

    // CSV header to stdout (kept pure for redirection).
    std::cout << "comparison,profile_a,profile_b,mean_adv,ci_lo,ci_hi\n";
    std::cout.flush();

    // ── Same-profile baselines: cross-seed build-noise floor per profile. ──
    for (const auto& prof : profiles) {
        sample_stats s = paired_adv(codec, keys, alphabet, prof, prof, n_reps, n_queries);
        emit_row("baseline", prof.label, prof.label, s);
    }

    // ── Cross-profile advantages: every unordered pair of distinct profiles. ─
    for (size_t i = 0; i < profiles.size(); ++i) {
        for (size_t j = i + 1; j < profiles.size(); ++j) {
            sample_stats s = paired_adv(
                codec, keys, alphabet, profiles[i], profiles[j], n_reps, n_queries);
            emit_row("cross", profiles[i].label, profiles[j].label, s);
        }
    }

    return 0;
}
