# Claude_memory — phase-balancing-qubo

Handoff note for starting a new Claude session. Last updated: **Thu 10 Dec 2026**.
Paste or attach this file at the start of the next session.

---

## 1. What this project is
- **Goal:** learn **greedy flip, QUBO, and QAOA** by applying them to a real EE problem, then run an honest, code-based **classical vs quantum benchmark**.
- **Problem:** phase balancing of single-phase loads. The 2-phase version is **number partitioning**, which maps to QUBO and then to Ising, with all-to-all couplings J_ij = 2·P_i·P_j.
- **Research question (from README):** how deep does QAOA need to be (depth *p*) before its samples help a greedy-flip local search more than random starts do, when every method gets the same sample budget?
- **Seed paper:** J. Wurtz, S. H. Sack, S.-T. Wang, "Solving Nonnative Combinatorial Optimization Problems Using Hybrid Quantum–Classical Algorithms," *IEEE Trans. Quantum Eng.* 5 (2024).
- **Data:** IEEE PES **European LV Test Feeder**, 55 single-phase loads with 1-minute profiles (`data/raw/European_LV_CSV/`).
- **Style rules (Non's preference):**
  - One repo containing only data, helpers, and notebooks. The explanations live inside the notebooks.
  - Half teaching, half research: assumptions, then math derived **by hand first**, then code, then results.
  - Built for re-reading and as a **portfolio piece**. Non pushes to GitHub himself.
  - No admin rights, so install with `pip install --user`.

## 2. Repo state (checked 10 Dec 2026)
```
README.md, requirements.txt (numpy scipy pandas matplotlib networkx pennylane pulp jupyterlab)
data/raw/European_LV_CSV/        original feeder CSVs
data/instances/instances.json    20 instances: N = 8, 12, 16, 20 × k = 0..4  (fields: N, k, idx, P_kW, n_reject); v2 = P_max ≤ S/2
helpers/qubo.py       bits_to_spins, spins_to_bits, loads_to_ising, loads_to_qubo,
                      ising_energy, qubo_energy, imbalance
helpers/classical.py  brute_force(P), delta_flip(s,P,D), greedy_flip(P,s0,rng,rule,tol,return_evals)
helpers/data.py       load_instances(...)
helpers/bench.py      (empty stub)
helpers/quantum.py    (empty stub)
notebooks/NB00_problem_framing.ipynb
notebooks/NB01_Number Partitioning.ipynb
results/bruteforce_optima.csv    N, k, S_kW, C_min, imbalance_%, n_opt, C_2nd, t_sec
test_everything.ipynb
```

## 3. Progress
| Step | Content | Status |
|---|---|---|
| NB00·S1 | Problem framing and assumptions (phase imbalance) | ✅ 23 Nov |
| NB00·S2 | Real data to instances, N = 8/12/16/20 | ✅ 24 Nov |
| NB01·S1 | Number partitioning to QUBO and Ising, by hand | ✅ 26 Nov |
| NB01·S2 | `qubo.py` plus brute-force check, giving `bruteforce_optima.csv` | ✅ 27 Nov |
| Side: QHack Q6·S2 | Pauli-string expval from samples: basis change plus parity sign (`Q6_Parity_signs.ipynb` in the Quantum Computing folder) | ✅ 10 Dec |
| NB02·S1 | Instances v2 · Δ derivation · `greedy_flip` (+`return_evals`) · Takeaways Q1–Q4 with checks (`results/greedy_eval_budget.csv`): best wins on cost-to-95%, m̄≈5 at N=20 < break-even 10.1 | ✅ 14 Dec (Wurtz = best-improvement → default `best`) |
| NB02·S2 | SA + random restarts done on Mac 15 Dec, copied to Windows 16 Dec (`classical.py` greedy_multistart + simulated_annealing, `results/sa_vs_multistart.csv`, Takeaways 1–5) | ✅ 22 Dec (review notes fixed, node #134 done) |
| NB02·S3 | KK + exact MILP: notebook `NB02_S3_Karmarkar-Karp and MILP.ipynb` + TODO stubs `karmarkar_karp`, `milp_exact` in classical.py (solver = scipy.optimize.milp/HiGHS, not pulp) | ✅ 24 Dec (MILP fix: no ub on t, status checks; Non's math + Takeaways in notebook; node #135 done). Key finding: real-feeder instances are easy phase (κ<1), KK/MILP solve N=55 to |D|=0 W in ms → S4/NB05 need synthetic hard instances (κ>1, several seeds), gap in W not approx ratio |
| NB02·S4 | Classical benchmark: notebook `NB02_S4_Classical benchmark.ipynb`, `helpers/bench.py` (sa_temperatures, solve_once, gap_W, is_hit). Families R (real, easy) + H (synthetic κ≈1.3, N=12/16/20 × 5 seeds, seed 2027). Budgets 200–4000, 50 trials, paired sign test. TODO for Non: BITS (step 1), sign_test | ✅ 29 Dec (node #136). Findings: multistart beats SA (this config) on H; KK = reference line; NB05 should test H N=16/20 with gap_W + P_hit, paired vs multistart; consider budget up to ~16k for N=20 |
| NB03·S1–S2 | QAOA p=1: notebook `NB03_QAOA p1.ipynb` (N=2 hand tracking, general p=1 formula, PennyLane check, grid search on NB00 toy + R(8,0)); TODO stubs in `helpers/quantum.py` (zz_p1, cost_p1, qaoa_cost, qaoa_probs) | ⏳ started 29 Dec |

Papers read for this project:
- Wurtz et al. 2024
- Power-grid hybrid-algorithm benchmarking
- QAOA evaluation case study
- Quantum-Enhanced Greedy Combinatorial Optimization Solver (9 Dec)

## 4. Decisions made
- **Instance fix (decided 2 Dec, ✅ DONE 10 Dec, option (a) P_max ≤ S/2; v1 in `_archive/`; borderline (20,3) P_max/S=0.499 noted in NB00 provenance).** In 6 of the 20 instances one load is larger than S/2, so the optimum is forced: the big load goes on one side and everything else on the other. That makes every solver look good. The affected instances, verified 10 Dec:
  `(N,k) = (8,1) (8,2) (8,3) (12,2) (16,0) (16,3)`.
  These also show up as the huge `imbalance_%` values in `bruteforce_optima.csv`.
  **Fix (~20 min, first task of NB02·S1):**
  1. In NB00, re-sample until P_max ≤ S/2.
  2. Overwrite `instances.json`.
  3. Re-run NB01 Section 2 to regenerate `bruteforce_optima.csv`.
- **Schedule:** study **Mon–Thu only**. Fridays are off, and holidays are skipped. Rescheduled 2 Dec with nothing cut. The source of truth is the Nonny-University learning path (computer campus).
- **Weekly paper prompt:** switched to project mode for the duration. Restore the original from `hermes/cron/_archive` when the project ends.

## 5. Remaining plan (target end ~14 Jan 2027)
| Date | Step |
|---|---|
| asap | NB02·S1: re-sample instances, then greedy flip, deriving Δ for number partitioning |
| Mon 14 Dec | NB02·S2: simulated annealing plus random restarts. Paper: *The Easiest Hard Problem: Number Partitioning* |
| Tue 15 Dec | NB02·S3: Karmarkar–Karp plus MILP exact (pulp) |
| Wed 16 Dec | NB02·S4: run the classical baseline benchmark |
| 22–23 Dec | NB03: QAOA p=1 tracked by hand, then code checked against the hand result |
| 29–30 Dec | NB04: γ–β landscape, depth p = 1…5, shot noise of the cost estimator |
| 4–5 Jan | NB05: hybrid QAOA + greedy (NNHA type-1); fair-budget comparison against p=0 |
| 6–7 Jan | NB06: full benchmark grid; approximation ratio and P(opt) plots |
| 11 Jan | Buffer |
| 12–14 Jan | NB07 results/limitations, README portfolio write-up, push to GitHub, self-test |

Cut-rule: drop QHack side nodes (Q8, Q11) before any NB step. **Never drop** the hand derivations in NB01 and NB03, or the fair-budget comparison in NB05.

## 6. Open questions to discuss
- **(parked 23 Nov)** The optimum's cost is 0.2² = 0.04 and the next best is 0.6² = 0.36. How does that gap affect QAOA's ability to separate the optimum from the next-best solution? (Hint: SNR in measurement.)
  The tool for answering it now exists from Q6·S2: each shot gives ±1, so σ = √((1−⟨P⟩²)/N). The cost is a weighted sum of Z_iZ_j terms, and σ_i·σ_j = (−1)^(b_i ⊕ b_j). Turn the gap into the number of shots needed to resolve it. Planned for NB04·S2.

## 7. How Non likes to be taught
- Respond in Thai, with technical terms in English.
- Use Notion-style formatting.
- Do the math step by step on paper first, then write short runnable code.
- Use EE analogies.
- For exercises, give hints, a quiz, and the final answer to check against, not the full solution.

## 8. Review notes NB02·S2 (checked 16 Dec, fixed by Non 22 Dec; kept for reference)
Code: `greedy_multistart` and `simulated_annealing` correct and all 5 tests pass. Perf only: SA calls rng per step (39 s total, fine); pre-drawing I/U arrays would be ~3x faster.
1. **Kernel order:** exec counts jump (2 → 4). Cell 15 prints "(20,0): T0 = 1.82" but the real (20,0) gives T0 ≈ 103 → `P` was redefined in a deleted cell. Label is wrong; the experiment itself is fine (uses each instance's P). Fix: Restart & Run All.
2. **Takeaway 1:** all medians check out. Suggest a paired per-instance comparison (who wins on each of the 5 instances) instead of median vs median: at N=20,B=2000 SA wins 2, loses 2, ties 1 → no crossover claim.
3. **Takeaway 2:** mechanism right (non-constant evals/start + nonlinearity of 1-(1-p)^M = Jensen). Missing check: compute the prediction per instance (M_i = 2000/evals_i from greedy_eval_budget.csv, p_i from greedy_random_starts.csv) and compare with each measured P_hit.
4. **Takeaway 3:** no uncertainty stated. SE ≈ 0.06–0.07 with 50 trials, so 0.78 vs 0.86 is within noise. Note that the baseline knob set gives 0.78 here vs 0.82 in the main run: that difference is the noise floor itself. Add: picking the best knob from these runs = selection bias, and it costs 3× budget.
5. **Takeaway 4:** markdown $ bugs (`$\kappa = 0.926$$`, `N=16, 20$ (`). "Local minima grow faster than global optima" is a hypothesis, not measured → label it, or measure it (count distinct local minima reached by greedy).
6. **Takeaway 5:** good. Remind that NB02·S4 also includes KK + MILP from S3. The B=200 point gives only ~2 greedy starts at N=20.
7. **Format:** "Math by han" typo; `**$$เท่ากัน!$$**` (Thai inside $$, same bug as NB02 S1); cell 19 "# Step 5 : Analyze" → "## Takeaways"; empty last cell; step 2: at T→0 SA still accepts ΔC=0 moves, so it does not stay perfectly still at a local min.
8. Not yet done: Nonny node #134 not marked; S2–S4 / Q8·S1 reschedule proposal (14 Dec) still waiting for ok; repo still not on GitHub.

**Schedule decision (22 Dec):** Non chose to leave the delayed schedule as is (no reschedule) and catch up on S3, S4 and later steps during the year-end break.
