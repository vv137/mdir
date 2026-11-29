# D[short-run-skins]

Recorded at its merge.

**A run too short to search the skins (D281), whose reaches are `"AUTO"`, on the groups that `neighbor_structure = "AUTO"` chose, and without an entry of the cache for its key, takes the outer reach at the cutoff + 4 Å instead of D261's cutoff + 3 Å; the inner reach stays D261's, and the source is `rule`.** Issue #1082. The derivation and the sweep are in [neighbors.md](../neighbors.md), Section 6.6.

## 1. The three routes of #1082

1. **A cached choice of the same key.** This route exists already. `chooseSkins` reads the cache before the length test, and the key (D401) names no step count. So a short run of a key that a long run searched takes its choice (`cached`). It does not help a new system, a new build, or another ensemble, temperature, or step: each of these is in the key, and only a long run writes an entry. Loosening the key is a change to D401 and is not made here.
2. **A lower threshold.**
   - [measured] On a 34,779-atom protein–DNA system in a hexagonal cell and on JAC, NPT and NVT (RTX 4090, mixed, 2 fs, main), `MDIR_SKIN_SEARCH=always` took 167, 123, 152, and 114 s. Of that, 82 to 89% was the compilation of the candidates.
   - [measured] It gained 4.1, 5.6, 2.6, and 5.2 µs a step over D261's reference.
   - [derived] So the search pays back after 4.1, 2.2, 5.9, and 2.2 × 10⁷ steps (1.4, 0.76, 1.4, and 0.52 × 10¹² particle-steps). The threshold of 5 × 10¹² is 3.6 to 10 times that, and a run of 10⁴ steps never pays.
   - [derived] A lower threshold therefore does not serve short runs. It would charge the reference's compilation (24–30 s) to runs whose budget then falls below 3. The threshold is left as it is.
3. **A rule.**
   - [measured] The cost model of D281 does not rank the candidates on the 34,779-atom system. With the intervals measured there, it placed 15.5 / 12.6 Å at 0.996 of the reference and 16.5 / 12.65 Å at 1.004; the measurements gave 1.004 and 0.982.
   - So the rule comes from a sweep of the outer skin, not from the model: neighbors.md, Section 6.6, on four systems, two jobs in reverse orders.
   - [measured] 4 Å was faster than 3 Å in all twelve pairs, by 0.2–2.7%. No other skin was faster in every pair.

## 2. The rule

- **Where it applies.** The reaches are `"AUTO"` or not given, the structure is the groups that `AUTO` chose, `canSearchSkins` holds, the cache has no entry, and the run is below the length of a search.
- **The reaches.** The outer reach is the cutoff + 4 Å; the inner reach is D261's.
- **Where D261 is kept.** A cell whose least edge × 0.999 is shorter than that reach keeps D261's, and the reason says so.
- **Untouched.** A long run searches from D261's reference as before. A cached choice comes first. `GROUPS` given (default cutoff + 1.5 Å), the matrix, the CPU, and the deterministic mode keep their defaults.
- **The record.** `pairlist_distance_source = "rule"` with `pruned_distance_source = "default"`, `skin_search.source = "rule"`, and the reason: `a short run: N particles times S steps, below 5e+12; the rule of short runs: the cutoff + 4 Ang`. The same appears in the `MDIR: skins:` line of the log (shown for this source), in `mdir check`, and in `Program.plan`. The schema adds `rule` to the three enumerations.
- **Overrides.** A number for `pairlist_distance`, or `MDIR_SKIN_SEARCH=never`, keeps D261's default. `MDIR_SKIN_SEARCH=always` searches.

## 3. What it changes

- [derived] The pairs within the cutoff are the same at every step (D281, neighbors.md Section 6.1); the order of the sums follows the reach. A short run on the AUTO groups therefore gives results that differ from before by rounding. In mixed precision the order already depended on the reach.
- The documented default of D261 changes for these runs. *Ruled* (the maintainer on PR #1083, 2026-11-29): option (a), the outer reach at the cutoff + 4 Å under the conditions above, the inner reach as D261 sets it; a number for `pairlist_distance`, or `MDIR_SKIN_SEARCH=never`, keeps the old default.

## 4. Measurements against main

**Setup.**
- RTX 4090, mixed, 2 fs, the keys of the controls not given.
- Two jobs, two passes each in alternating order, reversed in the second job.
- µs a step: the 10%-trimmed mean of the row intervals of the second half.
- The outer reach was the cutoff + 4 Å on the branch and + 3 Å on main.

| System | main | branch | branch / main |
|---|---|---|---|
| Protein–DNA, 34,779 atoms, NPT (AUTO step graph) | 238.2 / 240.1 | 233.4 / 235.9 | 0.980 / 0.983 |
| Protein–DNA, NVT (AUTO step graph) | 230.0 / 232.3 | 225.4 / 228.7 | 0.980 / 0.984 |
| JAC NPT (AUTO step graph) | 128.5 / 125.4 | 126.5 / 124.1 | 0.984 / 0.990 |
| JAC NVT (AUTO step graph) | 117.8 / 116.0 | 116.3 / 114.6 | 0.988 / 0.988 |
| Factor IX NPT | 281.9 / 278.8 | 280.8 / 277.4 | 0.996 / 0.995 |
| Cellulose NPT | 1088.1 / 1081.6 | 1081.7 / 1075.6 | 0.994 / 0.995 |

[measured] No system was slower. The branch's rows of the protein–DNA system and JAC ran with `step_graph = "AUTO"`, which there resolves to SPANS, the value of main without the key (D[auto-step-graph]). The Amber suite's controls give `pairlist_distance`, so the rule does not reach them.
