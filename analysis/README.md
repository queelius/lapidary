# analysis/

Standalone Python analyses for the codec-controlled retrieval work
(towell2026codec). These are research scripts, not part of the C++ build.

## skewed_realizability.py (theorem T4b)

Exhaustively enumerates every GF(2) subspace of GF(2)^M (subspace counts checked
against the Galois numbers 67 at M=4 and 2825 at M=6) and settles the open skewed
case of T4: a variable-length prefix codec is GRADED (some W meets distinct hit
classes in distinct positive proportions, e.g. the skew {1,2,3,3} codec with W =
span of all four stored codewords gives q = (1/2, 1/4, 1/8, 1/8)), while balanced
codecs stay SHARP. It verifies the flag formula q(v) = h_v * 2^(dim(W cap C_len)
- dim W) against brute force for all W, the non-increasing-ladder consequence, the
full-span punchline q(v) = 2^(-len(v)), and that a uniform target is unreachable
(min-TV = 1/4 > 0) while the designed 2^(-len) law is reachable. The same facts
are gated in `tests/v3/test_skewed_realizability.cpp` (tag `[skewed]`), which
reuses the real `lapidary::prefix_codec`. Pure Python; run `python3
analysis/skewed_realizability.py` (exits non-zero on any failure).

## cogirth_robustness.py (theorem T5b)

Computes the matroid COGIRTH d* of the stored column system over the value
quotient Q = GF(2)^k (one column per stored KEY, WITH multiplicity) and confirms
that d* is the exact adversarial erasure budget before codec control collapses.
Verifies the closed form d* = (K/2)*m on full K-value support and d* = m on a
basis support (k = 2, 3, 4); that d* is a genuinely new number (= (K/2)m for the
grid, = m for a basis), distinct from log2 K and from the trivial distinct-pattern
cogirth 1; that the collapse at r = d* (rank k -> k-1) lands on the EXACT T4 step
TV = 0.5 in closed form; that the targeted (adversarial) erasure curve breaks at
exactly r = d* while a uniform random r-subset stays full rank well past it (the
random first-break is far above d*, so d* is the adversarial onset and a tight
lower bound on random collapse); and the m_min bridge d* >= (K/2)*m_min across 400
random non-uniform profiles, with a binding profile achieving equality. This
LOWER-BOUNDS the cogirth by per-class redundancy and converts T5's previously-open
m_min conjecture into a theorem. The same facts are gated against the real
`lapidary::prefix_codec` and ribbon-based `encoded_retrieval` in
`tests/v3/test_cogirth_robustness.cpp` (tag `[cogirth]`), where the broken step is
measured at 0.50000. Pure Python, exact integer / dyadic arithmetic; run `python3
analysis/cogirth_robustness.py` (exits non-zero on any failure).

## coincidence_oracle.py (experiment E4)

Studies the multi-instance "coincidence oracle" attacker from the cipher-maps
work, instantiated for codec-controlled retrieval, and confirms the corrected
defender direction with an independent Monte Carlo simulation.

### What it does

A shared-function deployment publishes t cipher-map instances over the same key
set S and the same value assignment f; the instances differ only in their
per-instance non-member randomness. For codec-controlled retrieval the
non-member output of one instance is a draw from the codec's codespace shares
alpha (alpha(v) = |class(v)| / 2^M, summing to 1 over the full codespace). The
coincidence oracle predicts "k in S" iff all t observed outputs are equal. For a
member, all t outputs equal f(k), so the coincidence event always holds; for a
non-member, the t outputs are i.i.d. draws from alpha and coincide with
probability sum_v alpha(v)^t. At a balanced prior the attacker accuracy is the
closed form

    acc(t) = 1 - (1/2) * sum_v alpha(v)^t.

Write S(t) = sum_v alpha(v)^t. The script:

1. Defines K = 8 codecs of varying concentration: `uniform` (alpha = 1/8 each),
   `huffman` (a Kraft-tight dyadic prefix code, shares 1/2, 1/4, ...),
   `intermediate_zipf` (a mild Zipf skew), and `intermediate_padded` (one value
   holds 0.90 of the codespace).
2. Computes acc(t) from the closed form for t = 1..8.
3. Runs a Monte Carlo of the attack (member probes are deterministic and always
   classified correctly; non-member probes draw t i.i.d. values from alpha and
   are misclassified exactly when those draws coincide), replicated to give a 95%
   confidence interval, and checks that the closed form lies inside the CI for
   every (codec, t).
4. Runs a DIRECTION CHECK and prints an unmissable conclusion.

The Monte Carlo attack model is faithful to the source experiment in
`~/github/bernoulli/src/bernoulli/experiments/14_coincidence_oracle.py`.

### How to run

Requires `numpy`.

    python3 analysis/coincidence_oracle.py

Optional arguments (defaults run in well under a minute and are deterministic):

    python3 analysis/coincidence_oracle.py --trials 200000 --reps 12 --seed 2026
    python3 analysis/coincidence_oracle.py --results-md /path/to/results.md

The script exits non-zero if the Monte Carlo disagrees with the closed form or
if the corrected direction fails to hold, so it doubles as a regression check.

### The corrected direction (concentrated wins against the coincidence oracle)

For fixed sum_v alpha(v) = 1 and t >= 2, S(t) = sum_v alpha(v)^t is MAXIMIZED by
a CONCENTRATED (Huffman-like) distribution and MINIMIZED by the UNIFORM
distribution (where S(t) = K^(1-t)). Since acc(t) = 1 - S(t)/2, a concentrated
codec drives the attacker accuracy DOWN toward 1/2 (the best possible defense)
while the uniform codec drives it UP toward 1 (the worst defense). Attacker
accuracy is therefore monotone DECREASING in concentration: concentrated /
Huffman codecs are the BETTER defense against the coincidence oracle, and uniform
is the WORSE. At t = 4 the script reports uniform attacker accuracy ~0.999 versus
huffman ~0.967 (and ~0.672 for the most-concentrated padded codec), confirming
the ordering. This CORRECTS the inverted reading that claimed uniform defends
best: that reading appears in the pre-fix state of
`~/github/bernoulli/src/bernoulli/experiments/RESULTS_14.md` (the inversion was
corrected there in commit `1a8bebe`, 2026-05-17, R7 CRIT-1; it survives in that
file's git history and the matching cipher-maps section 10.6 should be checked
and corrected in the same direction).
