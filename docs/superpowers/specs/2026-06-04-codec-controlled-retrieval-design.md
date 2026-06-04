# Codec-Controlled Non-Member Output of XOR Retrieval (Research Design, SP2)

- **Date:** 2026-06-04
- **Author:** Alexander Towell (`lex@metafunctor.com`, ORCID 0000-0001-6443-9897)
- **Status:** DRAFT (pending user review)
- **Repo (research):** `maph` (constructions playground)
- **Destined paper:** `towell2026codec` (confidentiality companion to `cipher-maps`, into `trapdoor-computing/papers/`)
- **Hub:** `bijou` (new perfect-hashing program monorepo; see Appendix A)
- **Source note this supersedes/extends:** `docs/CODESPACE_NONMEMBERS.md`

---

## 0. TL;DR

Homogeneous ribbon (XOR) retrieval is a *free distribution-transforming decoder*: the value it returns for a **non-member** key is uniform on the GF(2)-span of the stored codewords, so a public codec fixes the off-set value distribution, which is **independent of how often each value was stored**, depending only on *which distinct values appear*. We will (1) turn this into theorems, (2) state and prove a **direction-safe** frequency-analysis security result from the independence property, (3) validate empirically with replication and CIs, and (4) correct and reconcile the inverted coincidence-oracle reading flagged in `cipher-maps` §10.6. Randomized encoding (white-box) is a **named, deferred extension**.

---

## 1. Context & positioning

### 1.1 The layered stack

| Layer | Repo | Role for this work |
|---|---|---|
| Theory | `bernoulli/` | Abstract codec-output law (`bernoulli_maps`, singular-hash-map): `P(v) = Σ_{z∈code(v)} 2^{-|z|}`. **Random-oracle** construction. |
| **Constructions** | **`bijou/` (maph)** | **This work**: the *linear-retrieval* realization plus the span theorem plus experiments. |
| Applications | `trapdoor-computing/` | `cipher-maps` (abstraction, PoPETs 2027) cites `towell2026codec`, which is this work's paper. |

### 1.2 Novelty ledger (from targeted + broad literature scouts, 2026-06-03)

| Claim | Status | Action |
|---|---|---|
| **A.** Codec codespace controls non-member output (the formula `P(v)=Σ2^{-|z|}`) | **Already ours** (singular_hash_map; honey-encryption DTE is the external cousin), for a *random oracle* | **Cite, present as baseline.** Do not headline. |
| **B.** The same law survives the move to **ribbon/XOR linear retrieval** (output = XOR of solution rows, not a fresh hash) | **Novel.** All retrieval lit (Bloomier, ribbon/BuRR, binary-fuse, FOCS'25) says only "non-members return junk." | Lead support. |
| **C.** Sharp **GF(2)-span threshold**: output uniform on `W = span{stored codewords}`; codec-control iff `W` is transversal to the codec's class partition | **Novel, found nowhere internal or external.** | **Headline.** |
| Security: structural frequency-hiding via the **non-member channel of linear retrieval** | Goal (freq-hiding) is crowded (PANCAKE/FSE/NKW) and the *headline* collides with our own `cipher-maps` | Narrow to "non-member channel of XOR retrieval"; frame as **independence**, not a comparative claim. |

**Must-cite:** singular_hash_map / `bernoulli_maps` (self), `cipher-maps` (self), Honey Encryption + DTE (Juels-Ristenpart 2014; Cheng et al. 2019), Ribbon (Dietzfelbinger-Dillinger-Graf-Walzer SEA'22 / JACM'25) + Gauss-elimination (Dietzfelbinger-Walzer STACS'19), Bloomier (Chazelle et al. 2004), PANCAKE (Grubbs et al. 2020), FSE (Lacharite-Paterson 2018), NKW (Naveed-Kamara-Wright CCS'15), binary-fuse / xorf uniform-fill (Graf-Lemire 2022). **Must-differentiate (priority):** (1) singular_hash_map: identical formula, different construction; (2) `cipher-maps`: overlapping security goal, random-oracle/RecSplit backends only, *no linear backend*; (3) Honey-Encryption DTE: assumes a uniform seed rather than *proving* uniformity from structure; (4) PANCAKE/FSE: same goal, different layer/mechanism.

---

## 2. Formal setup & notation

(Notation aligned with `cipher-maps` where possible: `α(v) := |class(v)|/2^M` is the codec's *codespace share*.)

- Member set `S ⊆ keys`, `|S| = n`. Value alphabet `V`, `|V| = K`. Storage map `val: S → V`.
- **Codec** of width `M`: `enc: V → {0,1}^M` (canonical codeword) and `dec: {0,1}^M → V`. **Class** `class(v) := dec^{-1}(v) ⊆ {0,1}^M`; `α(v) := |class(v)|/2^M`. (Fixed-width `M` for the core theorems; prefix/variable-width generalization noted in §8.) Codeword of a key: `c(x) := enc(val(x))`.
- **Homogeneous ribbon retrieval** solves, over GF(2), `A z = b` where row `a_x ∈ {0,1}^m` is the band-indicator of key `x`'s slot set `h(x)`, `b_x = c(x) ∈ {0,1}^M`; the solution `z ∈ ({0,1}^M)^m` is the `m x M` slot matrix, `m ≈ n/(1-ε)`.
- **Lookup:** `L(y) := a_y^⊤ z ∈ {0,1}^M`; **output:** `out(y) := dec(L(y))`. For `x∈S`, `L(x)=c(x)`. For a non-member `y`, `a_y` is the hash-determined band indicator.
- `W := span_{GF(2)} { c(x) : x ∈ S }` (the **stored-codeword span**). `R(z) :=` row space of `z`.

---

## 3. Claims to establish

Each tagged **[prove]** (target a clean proof) or **[characterize]** (prove a bound if clean, else pin down empirically).

- **T1. Idealized uniformity [prove].** Under the idealized incidence model (`a_y` uniform on `{0,1}^m`), `L(y) ~ Uniform(R(z))`. *(Image of a uniform vector under the linear map `a ↦ a^⊤z` is uniform on its image.)*
- **T2. Span identification [prove].** For a solvable ribbon system with `n ≥ M` and the usual rank conditions, `R(z) = W`. Hence `L(y) ~ Uniform(W)` and `P(out(y) = v) = |class(v) ∩ W| / |W|`.
- **T3. Frequency independence [prove].** `W` depends only on `supp := {c(x): x∈S}` as a **set**, not on the multiplicities `|val^{-1}(v)|`. Therefore the non-member output distribution is invariant under any reweighting of storage frequencies preserving `supp`.
- **T4. Sharp codec-control threshold [prove].** "Codec controls output" (`P(out=v)=α(v)` for all `v`, the full-codespace law) holds **iff** the projection of `W` onto the codec's value-quotient `{0,1}^M / C` is surjective with uniform fibers (transversality of `W` to the class partition). For a balanced linear `K`-value codec (classes = cosets of a homophone subspace `C`, `dim C = M - log₂K`), the condition reduces to a rank/position constraint on `W`; characterize the **threshold number of distinct stored values** and prove the **transition is sharp** (below it, whole classes get zero mass). *Empirical anchor:* balanced 4-value codec at `M=4` holds at `k=3` distinct (TV 0.003), fails at `k=2` (TV 0.50).
- **T5. Real-incidence deviation [characterize].** Bound `TV(law(a_y^⊤z), Uniform(W))` for the actual band-indicator `a_y` (width `w`). Explain the empirically observed `|err| < 3%` at `N=30K`. Prove a bound in terms of `w` and hash mixing if clean; otherwise characterize empirically across `M` and `N`.

---

## 4. Security model: frequency-analysis resistance

**Lead claim, framed as indistinguishability (immune to the §10.6 inversion).**

### 4.1 Adversary & game (`FreqDist`)

Oracle-access adversary `A`. Fix a value support `supp ⊆ V` and a codec. `A` chooses two storage-frequency distributions `p₀, p₁` over `supp` (same support, different multiplicities). Challenger samples `b←{0,1}`, builds the retrieval structure from a key set realizing `p_b`, and gives `A` query access. `A` issues queries on **non-member** keys, observes returned values, and outputs a guess `b'`. Advantage `Adv = |2·Pr[b'=b] - 1|`.

### 4.2 Security statement

- **[prove]** *(Idealized.)* By **T3**, the non-member output distribution under `p₀` equals that under `p₁` (both `= |class(·)∩W|/|W|`, `W` set by the shared support). Hence `Adv = 0`.
- **[characterize]** *(Real.)* `Adv ≤ 2·TV` bound from **T5**; report the empirical residual.

This is an **independence/indistinguishability** result ("non-member outputs are identical regardless of storage frequencies"), *not* a comparative "codec X defends c-times better." That is deliberate: it sidesteps the direction error that produced the `cipher-maps` §10.6 / `RESULTS_14.md` inversion.

### 4.3 Reconciliation with the coincidence oracle (the §10.6 correction)

The multi-instance coincidence-oracle attack has accuracy `acc(t) = 1 - ½ Σ_v α(v)^t`. **Higher accuracy = worse defense.** `Σα^t` (`t≥2`, fixed `Σα=1`) is *maximized* by concentrated `α` and *minimized* by uniform `α`; therefore **concentrated (Huffman) codecs minimize attacker accuracy: they are the *better* defense against the coincidence oracle. Uniform is the worse defense.** The original "uniform defends 16x better" reading is inverted.

**The finding to state cleanly:** the two attacks pull opposite ways.
- *Frequency analysis* (single instance, recover `p_stored`) is defeated by **independence**: any **above-threshold** codec (T4), and the residual leakage is the public `q` itself; minimizing what `q` reveals about value-importance pulls toward **flat/uniform** `α`.
- *Coincidence oracle* (multi-instance, shared `f`) is defeated by **concentration**: Huffman `α`.

There is **no single most-confidential codec**; the optimum is attack-dependent. This refines and empirically grounds `cipher-maps`'s `(TV, L)` Pareto frontier **specifically for the linear-retrieval non-member channel**, using its own Le Cam / QIF apparatus (with the direction verified).

---

## 5. Experiment matrix

All in maph (extend `benchmarks/bench_codec_uniformity`; harness `ribbon_retrieval.hpp` + `prefix_codec.hpp`). Replication across seeds, report mean +/- 95% CI. Results land in `bijou/benchmarks/` (canonical) and feed the note.

| ID | Validates | Design | Pass criterion |
|---|---|---|---|
| **E1** | T2, T4 | TV(`out`, `α`) vs `rank(W)`, sweeping codecs (balanced-`K`, Huffman) by `M ∈ {4,8,16}` | Sharp transition at the predicted threshold; above-threshold TV toward 0 within CI |
| **E2** | T3, §4.2 | Fixed support, **wildly different** storage frequencies (e.g. 99/0.5/0.5 vs 50/25/25); compare non-member output dists | Dists identical within sampling noise (CI overlap); `Adv ≈ 0` |
| **E3** | T5 | TV(`out`, Uniform(`W`)) vs `N` up to **10M** (ε auto-scaled), by `M` | Deviation characterized; matches/explains the `<3%` anchor |
| **E4** | §4.3 | **Corrected, replicated** coincidence oracle (port/fix `bernoulli/.../14_coincidence_oracle.py`); place codecs on the attack-dependent frontier | Direction correct (concentrated wins); E2 vs E4 tension demonstrated |
| **E5** *(opt.)* | §4.3 | Le Cam tightness: Bayes vs logistic vs 1-NN distinguisher for `FreqDist` | Bayes meets Le Cam UB within sampling noise |

---

## 6. Deliverables & success criteria

**Deliverables (in maph):**
1. Theorem-grade technical note (extends/replaces `docs/CODESPACE_NONMEMBERS.md`): T1 to T5, §4, the §4.3 reconciliation, the cite/differentiate ledger. Self-contained and citable; becomes the substance of `towell2026codec`.
2. Experiment code (E1 to E4, E5 optional) plus reproducible results with CIs.
3. Tests for any new code, per maph discipline (Catch2 v3, one file per header; codec/retrieval invariants; `static_assert` concept checks).

**Success criteria:**
- T1 to T4 proved; T5 bounded or empirically characterized.
- E1 to E4 pass with CIs; the §10.6 inversion corrected and the E2 vs E4 tension demonstrated.
- Note positions novelty correctly (B/C lead; A cited as baseline; self-collision managed).
- maph build green, new tests pass.

---

## 7. Scope boundaries / non-goals

- **Deferred extension (not now):** randomized encoding: wire `encode_random` into `encoded_retrieval::builder` (open Q#5, white-box angle). Named, not built.
- **Out:** membership-privacy and white-box-confidentiality framings (we lead with oracle-access frequency analysis).
- **Out:** SP3 paper drafting (Phase 2, papermill in `trapdoor-computing/papers/`).
- **Out:** `bijou` full consolidation (light hub only; maph & phobic stay standalone).
- **Out:** the maph algorithm-completeness backlog (RecSplit/BBHash/shock_hash/PTHash), tracked in the `bijou` roadmap, not this spec.

---

## 8. Risks & open questions

- **T4 exact form** may be subtle for **non-linear / variable-width (prefix) codecs** (classes not cosets). Core theorems fix width `M`; generalize after.
- **T5** may resist a clean closed form, so fall back to empirical characterization plus big-O in band width `w`.
- **Self-collision** with singular_hash_map / `cipher-maps`: managed by the §1.2 ledger; a reviewer who finds the identical formula uncited treats the paper as overclaiming.
- **§10.6 source bug** lives in `bernoulli/.../RESULTS_14.md` too; E4 should fix both writeups or flag the source.
- **Timing:** PoPETs 2027 cycle for the companion is SP3's concern; not gating SP2.

---

## 9. Sequencing

**Program:** SP1 (scaffold `bijou`) then **SP2 (this research)** then SP3 (paper, Phase 2). SP1 and SP2 are decoupled: SP2 runs in maph regardless.

**Within SP2 (research-first):** prove T1 to T2, then T3, then T4 (the headline), then characterize T5, then the §4 security statement, then E1 to E4 (E5 optional), then write the note.

---

## Appendix A: SP1, the `bijou` hub charter (light bootstrap)

**What:** new top-level monorepo `~/github/bijou/`, peer of `bernoulli/` and `trapdoor-computing/`; the **constructions** layer of the perfect-hashing program. **Links** to standalone maph & phobic (does *not* absorb them).

**Skeleton:**
- `CLAUDE.md`. Program charter: the theory/constructions/applications stack; what belongs here (PHF/retrieval/approximate-structure constructions, papers, benchmarks) vs. in `bernoulli` (type theory) vs. `trapdoor-computing` (confidentiality apps); pointers to maph (C++ playground) and phobic (production C11/Python).
- `ROADMAP.md`. The codec thread (this work), the algorithm-completeness backlog (from maph `OPTIMIZATION_NOTES`: RecSplit to 1.8 b/k, BBHash level tuning, shock_hash seed coding, PTHash scale), and the "which-structure-when" multi-distribution study idea.
- `papers/`. Home for `towell2026codec`'s construction note and future PHF papers (the confidentiality *paper* itself stays in `trapdoor-computing`).
- `bib/` + notation. Shared bibliography (seed from the §1.2 ledger) and notation conventions aligned with `cipher-maps`/`bernoulli`.
- `benchmarks/`. Canonical results landing area (E1 to E4 outputs).
- `README.md`. The stack diagram plus links to maph, phobic, bernoulli, trapdoor-computing.

**Note:** scaffolding `bijou` creates a new top-level repo, a separate light step to be confirmed before execution (it is an outward/structural action, not part of the in-maph research).

---

## Appendix B: cite / differentiate ledger

See §1.2. Maintained here as the single source of truth for the note's related-work section; copy into `bijou/bib/` on scaffold.
