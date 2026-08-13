# Mnemosyne — EXPERIMENTS LOG (reconstructed)

**Status:** DRAFT reconstruction, read-only pass. Nothing in the repo was modified.
**Repo:** `/home/user/development/diffusion_model` (HEAD `7252fda`, 2026-08-01 14:51:19 -0400, 98 commits, no public remote).
**Sources:** `git log` (all 98 commits), `docs/research/*.md`, `docs/research/_archive/`, `_artifacts/`, `_gatekeeper/`, plus on-disk artifact checks.
**Evidence rule used here:** a claim is marked EXISTS only if a tracked file, a commit sha, or an on-disk artifact backs it. Everything else is marked PLANNED or UNVERIFIED.

---

## 1. What the programme actually was

Between **2026-07-30 and 2026-08-01** (three calendar days, 51 commits from `7976c91` onward) the repo ran a structured research protocol commissioned by an external tool, **spacedock@0.26.0** (`docs/research/README.md:2`). It is a stage machine with two entity kinds and gated transitions:

- concept lifecycle: `concept → ideate → expanded (terminal)`
- hypothesis lifecycle: `hypothesis → propose (gate) → pilot (gate, parked) → full (parked) → analyze → conclude (terminal)`
  (`docs/research/README.md:8-46`)

Roles visible in commit subjects and file bodies: an **ideator/author**, a **gatekeeper** that reviews a propose-stage protocol against ten rules G1–G10 (`docs/research/_gatekeeper/propose-review-guideline.md`), and a **captain** that routes, approves and rejects (`6021b9c` "captain routing"; `a92e01d` "rejected at propose gate"). Verdicts and lessons are appended to `_artifacts/self-learning.md`.

**The mission** (`docs/research/README.md:52-56`): a core agentic LLM that runs on <gpu-host> (RTX 4070 Ti 12GB + RTX 3090 24GB), trustworthy enough to drive other models, at latencies where agentic work completes.

**The actual scientific content of the programme was an audit, not a training run.** Its standing rule was "re-audit before spend" (`docs/research/README.md:63-71`): the repo's founding 2024 assumptions — (a) diffusion is faster and refines better than AR, (b) HRM-style recurrence is unsuitable (tabled Dec-2024), (c) agentic training data is scarce — were each to be re-tested against 2026 literature and against this repo's own past code **before any new GPU time was spent**. Three of the four concluded experiments are premise audits. The programme's net finding was that **two of the three founding premises were dead and the repo's own historical speedup numbers were fabricated**, which redirected the project away from bespoke recursive-diffusion toward fine-tuning an off-the-shelf quantized LLM.

No model was trained, and no GPU measurement was taken, under this protocol. Every number in the log below is either (i) a literature citation, (ii) a 2024–2025 legacy number that the audit itself classified as `kind: theater`, or (iii) a target that was never measured.

---

## 2. Experiment table

Stage/verdict are read from YAML frontmatter of each entity file; the "reached" column reflects the terminal state actually recorded, cross-checked against commit subjects.

| ID | Question | Stage reached | Verdict | Evidence behind verdict | Surviving artifact | Interrupted? |
|---|---|---|---|---|---|---|
| **exp0001** agentic-core | Which route gives a trustworthy fast agentic core on 12/24GB? (root concept) | `expanded` (terminal) | **PASSED**, score 0.9 | Ideation produced 4 route hypotheses + a dataset audit; ACs are process ACs, not empirical (`_archive/exp0001-agentic-core.md:37-48`) | Entity + `_artifacts/exp0001-agentic-datasets-audit.md` (185 lines, tracked). Archived `e77b668`, concluded `ce757a5` | No |
| **exp0002** recursive-depth diffusion | Does the 2024 diffusion+recursion bet still hold? (concept for what the repo built 2024–2025) | `expanded` (terminal) | **REJECTED as framed**, score 0.6 | exp0011 re-audit: diffusion speed advantage eroded, refinement premise refuted; recursion kept but decoupled from diffusion (`_archive/exp0002-...md:135-152`) | Entity; commits `8ebf6af`, `5ab9fae`. Its `stage-reports/ideate-exp0002-stage-report.md` is **deleted in the working tree but still tracked** (uncommitted deletion) | No |
| **exp0003** HRM contradiction audit | Which is right — the Dec-2024 "HRM unsuitable" tabling or the Jul-2025 "3.67×" claim? | `expanded`/conclude (terminal) | **REJECTED — contradiction moot, all three numbers are theater**; confidence LOW | Read-only code inspection under a pre-registered 6-rule protocol + 9-row decision matrix. Findings: hardcoded step counts (`hrm_vs_pwa_comparison.py:51,59,104,112,124`); all timing under `torch.no_grad()` so "training steps" were never measured; `models/hrm_true_implementation.py` present but **not invoked** by the tests that produced the numbers; MLflow/cluster down at claim time (`pwa_test_results.json` = 0.0 success, all `Connection refused` to <gpu-host>:30333) | Entity (357 lines, richest doc in repo); the inspected code all still exists **untracked** in the working tree. Commits `1762f02`→`ca51f50`→`e5e7fb3`→`6b25acd`→`11a2076` | No |
| **exp0004** graph representations | Do graph representations/GNNs give a small core structured reasoning that dense transformers lack? | `expanded` (terminal) | **PASSED**, score 0.5 | 34-paper two-route survey (inside-the-model vs around-the-model); recommendation: around-the-model (DAGs, graph memory) is lower risk (`_archive/exp0004-...md:180-190`). No experiment run | Entity + 4 child hypotheses exp0013–exp0016. Commits `c390d03`, `2fbdee2`, `37495fd` | No |
| **exp0005** HRM Phase 2 (backfill, Dec-2024 work) | Did HRM+PWA integration speed up training? | `conclude` (backfilled, never live) | **INCONCLUSIVE**, confidence low | Reported 3.67× time / 2.0× step; both re-labelled `kind: theater` by exp0003 with trust caveats in frontmatter (`exp0005-...md:18-32`) | Entity only; source doc `docs/research/HRM_IMPLEMENTATION_FINDINGS.md` is **untracked**. MLflow run `0bb99352d1b643eaad77416b99e0c2af` listed as unresolved | No |
| **exp0006** HRM Phase 3 (backfill) | Does a faithful recurrent HRM beat the PWA baseline? | `conclude` (backfilled) | **INCONCLUSIVE**, score 0.3 | 0.82× vs PWA, 0.4× vs baseline, convergence plateau 0.5 vs 0.9 threshold — all marked `kind: theater` post-exp0003 (`exp0006-...md:19-33`) | Entity; `models/hrm_true_implementation.py`, `models/hrm_with_act_supervision.py`, `scripts/validate_hrm_paper.py` exist on disk but are **untracked** | No |
| **exp0007** data-scarcity premise | Is the 2024 "agentic data is scarce" assumption still true in 2026? | `expanded`/conclude (terminal) | **PASSED**, score 0.95, confidence high | Desk audit naming 8 dataset families (ReAct, AgentBench, HHH, DeepSeek/InternLM/Qwen SFT, planning, math/code) with sizes and licenses (`_artifacts/exp0001-agentic-datasets-audit.md`). **Caveat: AC-1 required each dataset to be verified by download; no download log, checksum or dataset card capture exists in the repo. Sizes are stated as ranges ("50K–200K", "200MB–2GB"), i.e. estimates.** | Entity + audit artifact; commits `ace8f96`, `db6fe78`, `b4fd2b1` | No |
| **exp0008** fine-tune quantized 13B | Does fine-tuning a 4-bit 13B on agentic trajectories hit ≥10 tok/s, <5s task, ≥85% tool-call accuracy on the 3090? | **`pilot`** — gate passed, execution never started | **none** (open) | Protocol reviewed by gatekeeper G1–G10, all PASS ("10/10"), commit `7252fda`. Advance note: *"execution held pending <gpu-host> probe."* | 478-line protocol entity — the most complete plan in the repo. **No code artifact:** `src/training/finetune_agentic_13b.py` and `src/evaluation/eval_agentic_suite.py` are named in the protocol (G5/G7) but **do not exist**; neither do `merged_agentic_5k.jsonl` / `merged_agentic_65k.jsonl` | **YES — mid-flight** |
| **exp0009** fine-tune quantized 7B | Same as exp0008 at 7B: is the capacity/speed trade worth it (≥12 tok/s, ≥80% accuracy)? | `hypothesis` (never proposed) | none | — | Entity only (99 lines), "Pilot Plan (Sketched)" | Stalled, never dispatched |
| **exp0010** bespoke diffusion agentic core | Does parallel denoising give ≤150ms plans, ≥2× faster than a fine-tuned 13B? | `hypothesis` (never proposed) | none | — | Entity only (107 lines). Related legacy code (SEDD/Mercury) exists in `src/models/` but was never run against this hypothesis | Stalled |
| **exp0011** AC-1 2024 premise re-audit | Do the three 2024 premises (diffusion speed / refinement / recursive depth) survive 2026 literature? | `hypothesis` with completed research; **never advanced to a terminal stage** | **MIXED**, score 0.75, `run_status: complete` | Literature audit with named citations: P1 partially validated but eroded (Seed Diffusion 2,146 tok/s vs EAGLE-3 4.1–6.5× on AR); P2 **REFUTED** (DeepSeek-R1 self-correction; DiffusionGemma −16.1 GPQA, −19.2 AIME); P3 **HOLDS** for quality-per-parameter (Loopie-20B-A2B ≈ 30B dense MMLU 81.28; HRM-Text 1B; TRM). **All numbers are citations to external papers, not measurements taken here; several URLs are blog/aggregator sources.** Local HRM evidence explicitly excluded per exp0003 (`9d4a1f3`) | Entity (323 lines) | Left at `hypothesis` — status never reconciled with its own completed verdict |
| **exp0012** recursive/looped AR | Does looped-depth AR beat single-pass at matched parameters for quality-per-parameter? | `hypothesis` (filed `6021b9c`, never proposed) | none | Field basis inherited from exp0011; carries the exp0003 "honest-harness" rule as AC-3 | Entity only (49 lines) | Stalled — this is the surviving half of exp0002's bet |
| **exp0013** graph tokenization | Does graph tokenization give ≥10% absolute accuracy on graph reasoning in a 7–13B? | `propose` | none | — | Entity (74 lines); **no gatekeeper review section** — filed at propose but never gated | **YES — filed 2026-08-01, gate never ran** |
| **exp0014** graph-conditioned diffusion | Does graph conditioning improve structured generation vs unconditional diffusion? | `propose` | none | — | Entity (74 lines); no gatekeeper review | **YES** |
| **exp0015** dependency-DAG planning | Do explicit action DAGs give ≥15% task success vs flat action space? | `propose` | none | — | Entity (74 lines); no gatekeeper review. Flagged by exp0004 as the best-ROI route | **YES** |
| **exp0016** graph-structured memory | Does graph memory beat dense-vector RAG by ≥10% on long-context QA? | `propose` | none | — | Entity (76 lines); no gatekeeper review. Intended to reuse the repo's Titans memory code | **YES** |

There is no exp0000 and no experiment above exp0016. Numbering has a scar: `6ec9dcc` "renumber colliding experiment slugs to shared exp<NNNN> space" and `5e963c2` fixed the resulting stale references, so early slugs in older commits do not map cleanly to today's IDs (`fc6f059` corrects an exp0010→exp0002 mis-reference).

---

## 3. Interrupted mid-flight

The last commit is `7252fda`, 2026-08-01 14:51:19 -0400. Consistent with three background agents being stopped that day, three tracks were live and none was closed:

1. **exp0008 pilot track.** Advanced to `pilot` with a 10/10 gatekeeper pass and an explicit hold: *"execution held pending <gpu-host> probe"* (`7252fda`). The protocol's own scripts were never written. This is the single highest-value stranded item: a fully pre-registered, locally runnable fine-tune protocol with zero cluster dependency, one probe away from execution.
2. **exp0004 → exp0013–exp0016 propose track.** Four hypotheses filed at `propose` within minutes of each other (`2fbdee2`, 13:12), none reviewed by the gatekeeper. The gate is the next required step and it never ran.
3. **exp0002 / exp0011 / exp0012 routing track.** exp0002 was closed REJECTED-as-framed and exp0012 filed as its successor, but exp0011 still sits at `hypothesis` with a completed MIXED verdict in its body (frontmatter and content disagree), and exp0012 was never proposed.

Working-tree evidence of the interruption: `docs/research/stage-reports/ideate-exp0002-stage-report.md` is deleted but not committed, and 97 files are dirty overall, including all of the HRM code and configs that exp0003 audited (untracked).

---

## 4. What survives as runnable code vs. paper

**Exists and is tracked:** the SEDD / Mercury / Titans training and model stack under `src/models/`, `src/training/` (e.g. `sedd_model.py`, `mercury_optimized.py`, `train_smollm3_stage1.py`), Ray/k8s infrastructure, and the full 17-entity research corpus in `docs/research/`.

**Exists but is untracked** (would be lost by a naive clean): `models/hrm_true_implementation.py`, `models/hrm_with_act_supervision.py`, `hrm_vs_pwa_comparison.py`, `scripts/validate_hrm_paper.py`, `pwa_test_results.json`, ~30 `k8s/` HRM/PWA manifests, and `docs/research/HRM_IMPLEMENTATION_FINDINGS.md` — the primary source for exp0005/exp0006 metrics. **The evidence base of the repo's most rigorous audit is currently untracked.**

**Does not exist (planned only):** every artifact named by exp0008 (`src/training/finetune_agentic_13b.py`, `src/evaluation/eval_agentic_suite.py`, the merged agentic JSONL datasets), everything for exp0009/exp0010/exp0012, and everything for exp0013–exp0016 (`src/models/graph_tokenizer.py` etc.).

**Numbers with no artifact behind them:** the exp0008/0009/0010/0013–0016 targets (they are targets); the exp0007 dataset sizes (estimated ranges, no download evidence); every HRM speedup number (adjudicated as theater by exp0003); the exp0011 field numbers (external citations, not reproduced here).

---

## 5. Durable lessons recorded by the programme

From `docs/research/_artifacts/self-learning.md` (2 entries only — the log was itself incomplete when work stopped):

- **exp0003:** verify the harness actually measured the quantity claimed — step counts must derive from algorithm state, training steps require backprop — before adjudicating contradictory numbers. Measurement theater can be more coherent than reality and is still theater.
- **exp0007:** re-audit commodity assumptions annually; a three-year-old scarcity can become abundant supply before anyone questions it.

`_artifacts/WORKFLOW-REFINE.md` exists with a defined entry format and **zero entries**.

---

## 6. Open questions a publishable version must answer

1. Does the exp0008 protocol get executed, or is it published as a pre-registration? Its scripts do not exist.
2. exp0011's frontmatter (`status: hypothesis`) contradicts its body (completed MIXED verdict). Which is authoritative?
3. The untracked HRM evidence must be committed or explicitly declared lost, otherwise exp0003's verdict is unfalsifiable by a reader.
4. exp0007's PASSED verdict rests on an un-downloaded dataset survey. Either verify or downgrade to "desk survey".
5. exp0013–exp0016 sit at `propose` with no gate. Publish as proposals, or run the gate.
