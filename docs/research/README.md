---
commissioned-by: spacedock@0.26.0
entity-type: experiment
entity-label: experiment
entity-label-plural: experiments
id-style: slug
state: $inline
stages:
  defaults:
    worktree: false
    concurrency: 1
  states:
    - name: concept
      initial: true
    - name: ideate
    - name: expanded
      terminal: true
    - name: hypothesis
      initial: true
    - name: propose
      gate: true
    - name: pilot
      parked: true
      gate: true
    - name: full
      parked: true
    - name: analyze
    - name: conclude
      terminal: true
  transitions:
    - from: concept
      to: ideate
      label: turn a research direction into candidate experiments
    - from: ideate
      to: expanded
      label: the concept has been expanded into hypotheses
    - from: hypothesis
      to: propose
      label: prepare the protocol and evidence plan
    - from: propose
      to: pilot
      label: protocol passes review and can run a pilot
    - from: pilot
      to: full
      label: pilot justifies the full experiment
    - from: pilot
      to: hypothesis
      label: pilot found a revisable flaw
    - from: pilot
      to: conclude
      label: pilot falsified the hypothesis
    - from: full
      to: analyze
      label: full experiment complete; interpret evidence
    - from: analyze
      to: conclude
      label: verdict and follow-up routing recorded
---

# Agentic Core Research Workflow

**Mission:** develop a core agentic LLM that runs on <gpu-host>'s GPUs (RTX 4070 Ti
12GB + RTX 3090 24GB), trustworthy enough to drive both purpose-built and
off-the-shelf models, at response latencies where agentic work actually
completes.

This workflow turns research directions into falsifiable hypotheses, reviews
each protocol before execution, pilots before running full, and preserves every
verdict with its evidence. It holds two populations of entities: **live**
experiments moving through the stage machine, and **backfilled** findings
reconstructed from this repo's 2024–2025 experiment history and filed directly
at `conclude`.

**Standing rule — re-audit before spend.** The project's founding assumptions
are 2024-vintage: that diffusion offers a speed and long-horizon-refinement
advantage, that HRM-style recurrence is unsuitable (tabled December 2024), and
that agentic training data is scarce. The field has had two years to overturn
each. No new compute is spent testing a premise until the premise itself has
been re-audited against the current literature — including the HRM follow-up
line and the now-available long-horizon/agentic training datasets.

## Local Infrastructure Status

- **<gpu-host> = <lan-host>** (SSH up). The `<gpu-host>` address in
  `CLAUDE.md` is stale.
- **k3s is installed but not serving** (API port 6443 refused, probed
  2026-07-30). MLflow data from prior runs is dormant on that machine's disk,
  not destroyed; run IDs recorded in `unresolved_run_ids` may become resolvable
  when it returns.
- `pilot` and `full` are therefore **parked**: entities sitting there wait on
  infrastructure, not on people. Un-parking requires bringing k3s (or a simpler
  executor) back up and wiring the executor contract in `EXECUTOR.md`.

## Coexistence

`docs/research/` also contains pre-workflow research documents
(`HRM_IMPLEMENTATION_FINDINGS.md`, `papers/`, and the rest). They are
**evidence sources, not entities** — the status scanner keys on frontmatter
`status:` fields, which those files lack. Never add workflow frontmatter to an
evidence document; cite it from an entity's `metrics[].source` instead.

## File Naming

Each experiment lives as either:

- a flat markdown file `exp<NNNN>-<slug>.md` (default), or
- a folder `exp<NNNN>-<slug>/` containing `index.md`, when the experiment
  produces artifacts (run outputs, survey notes, transcripts) that belong
  alongside the tracker.

This workflow uses `id-style: slug`: the filename slug IS the identity. The
`exp<NNNN>` prefix is part of the slug, not a separate `id:` field. Concepts
and hypotheses share one `exp<NNNN>` number space. Slugs are lowercase,
hyphens, no spaces.

- One shared `exp<NNNN>` number space for all entities. Never mint suffix conventions (`exp0001h1`) or reuse a taken number; take the next free `exp<NNNN>`.

## Schema

Every experiment file has YAML frontmatter.

### Field Reference (template base)

| Field | Type | Description |
|-------|------|-------------|
| `title` | string | Human-readable experiment name |
| `status` | enum | One of: concept, ideate, expanded, hypothesis, propose, pilot, full, analyze, conclude |
| `kind` | enum | `concept` (research direction) or `hypothesis` (one testable protocol change) |
| `source` | string | Where this came from; `backfill` marks reconstructed history |
| `started` / `completed` | ISO 8601 | `YYYY-MM-DD`, `YYYY-MM`, or `unknown` — never guessed |
| `verdict` | enum | `PASSED`, `REJECTED`, or `INCONCLUSIVE` — set at terminal state |
| `score` | number | Optional priority, 0.0–1.0 |
| `worktree` | string | Working directory if the experiment needs one (rare here) |

### Extension fields (backfill and evidence provenance)

| Field | Type | Description |
|-------|------|-------------|
| `run_status` | enum | `completed`, `failed`, `partial`, `unknown` — whether the job ran, independent of what it established. A failed harness is `run_status: failed`, `verdict: INCONCLUSIVE`; it never becomes a finding. |
| `confidence` | enum | `high`, `medium`, `low` — strength of the evidence behind the verdict |
| `superseded_by` | string | Slug of the entity whose result replaces this one, or null |
| `configs` | list | Repo paths of the configs that produced (or define) the runs |
| `metrics` | list | Each entry: `name`, `value`, `source` (repo path where the number lives), `kind` (`reported` = prose claim, `measured` = data file) |
| `unresolved_run_ids` | list | MLflow run IDs cited in evidence but unresolvable while the cluster is down — recorded verbatim, never dropped |

`unknown` is a legal value; a missing required field is an error. Backfilled
entities are filed directly at `conclude` with `source: backfill` — they never
pretend to have passed gates that did not exist when they ran.

**Companion validator:** `scripts/ledger.py validate` (to be built) mechanically
checks this schema — enum membership, metric `source` paths exist on disk,
`configs` paths exist, `superseded_by` resolves, a `PASSED`/`REJECTED` verdict
cites at least one metric, and every `exp<NNNN>` slug cited in
`_artifacts/self-learning.md` resolves to a real entity. Run it before trusting
the ledger and after any file reorganization.

## Stages

### `concept`

A broad research direction is filed, in service of the mission.

- **Inputs:** the mission, prior findings (including backfilled verdicts),
  literature gaps, failed experiments, operator direction.
- **Outputs:** a concept entity with `## Direction` stating the theme, the
  rationale **dated to when it was formed**, expected value toward the mission,
  and known constraints (12–24GB VRAM, local-only serving, agentic latency).
- **Good:** concrete enough to generate falsifiable hypotheses; states which of
  its premises are stale-dated and need re-audit.
- **Bad:** "improve results" without a suspected mechanism; a 2024 rationale
  presented as current fact.

### `ideate`

An ensign reads the concept, prior learnings, backfilled verdicts, and current
literature, then writes 2–5 hypothesis entities.

- **Inputs:** concept entity, `_artifacts/self-learning.md`, concluded entities,
  current SoTA for the concept's area, available compute surface.
- **Outputs:** hypothesis entities each with one independent variable, named
  target outcomes, controls, acceptance criteria anchored to the mission's end
  value (tok/s and task latency on the actual GPUs, driving reliability, then
  quality), and expected artifact signatures. For a concept with stale-dated
  premises, the FIRST hypothesis is the premise re-audit itself.
- **Good:** each hypothesis can be falsified by a pilot (or, for a survey/audit
  hypothesis, by a bounded evidence review with named sources).
- **Bad:** one hypothesis containing several interventions; acceptance criteria
  in proxy metrics (speedup ratios, perplexity) with no tie to the agentic end
  value; skipping the re-audit and going straight to training runs.

### `expanded`

The concept has produced candidate hypotheses and no longer needs active work.

- **Inputs:** concept entity and generated hypothesis list.
- **Outputs:** concept body updated with links to the generated hypotheses.
- **Good:** later readers can see how the direction branched and which premises
  were re-audited.
- **Bad:** marking a concept expanded without creating or linking hypotheses.

### `hypothesis`

A queued, fully formed hypothesis. Each should include:

- `## Hypothesis` — the falsifiable claim and the single change.
- `## Independent variable` — exactly what changes. For archival/backfill
  hypotheses, the "variable" is the evidence question being adjudicated.
- `## Held constant` — controls and invariants.
- `## Target outcomes` — primary and secondary outcomes.
- `## Acceptance criteria` — pass/fail thresholds and audit requirements.
- `## Risk and validity notes` — leakage, confounds, cost.

### `propose` *(gate — Captain decides)*

The ensign authors the protocol package; the gatekeeper reviews it against
`_gatekeeper/propose-review-guideline.md` (rules G1–G10).

- **Inputs:** hypothesis entity, baseline protocol, prior learnings, domain
  constraints.
- **Outputs:** protocol diff, pilot plan, full-run plan, frozen or versioned
  execution artifacts, and a `## Gatekeeper review` block.
- **Good:** mechanically executable; changes only the declared independent
  variable; analysis rules written before results exist.
- **Bad:** hidden control changes, missing audit path, vague success criteria,
  a protocol that requires the offline cluster without saying so.

### `pilot` *(gate — Captain decides; PARKED while infrastructure is down)*

A focused pilot checks whether the intervention is real, measurable, and worth
a full run.

- **Inputs:** frozen or versioned pilot protocol.
- **Outputs:** pilot run directory (per `EXECUTOR.md`), audit/provenance check,
  outcome delta versus baseline, artifact-level evidence, and a
  go/revise/reject recommendation.
- **Good:** exercises the changed behavior without damaging controls.
- **Bad:** advancing to full because the result "looks promising" without a
  clean audit; running a pilot by hand outside the executor contract and
  pasting numbers into the entity.

### `full` *(PARKED while infrastructure is down)*

Run the full experiment using the same protocol that passed pilot, with only
the declared sample-size or coverage expansion.

- **Inputs:** approved pilot protocol and full-run plan.
- **Outputs:** full run directory, raw results, audit/provenance report, and
  headline effect estimate.
- **Good:** pilot and full differ only in declared coverage or sample size.
- **Bad:** changing method, controls, or scoring between pilot and full — the
  `-simple`/`-fixed`/`-final` filename chain of 2025 was exactly this
  anti-pattern, and it is why the backfill exists.

### `analyze`

Interpret the full experiment quantitatively and mechanistically.

- **Inputs:** run artifacts, audit report, baseline comparison, target
  outcomes, controls.
- **Outputs:** analysis answering: result, attribution, moved controls,
  remaining confounds, recommended next step.
- **Good:** conclusions distinguish confirmed effect, noise, underpowered
  signal, confound, and infrastructure failure (`run_status` carries the
  last one).
- **Bad:** treating a score delta as truth without checking mechanism and
  audit.

### `conclude`

Write the verdict and archive or promote.

- **Inputs:** analysis, acceptance criteria, audit result, follow-up routing.
- **Outputs:** final verdict with evidence pointers, caveats, mechanism, next
  action, and a one-line durable lesson appended to
  `_artifacts/self-learning.md`.
- **Good:** a future researcher can tell why the hypothesis was accepted,
  rejected, revised, or marked inconclusive — and every metric cited has a
  `source` path.
- **Bad:** terminal state without a verdict, evidence pointer, or follow-up;
  a lesson in the log citing no entity.

## Workflow-specific rules

- **One independent variable per hypothesis.** Change one protocol element at
  a time.
- **Fixed controls.** Hold controls, sampling, runtime, scoring, and inclusion
  criteria constant unless the hypothesis is specifically about one of them.
- **Pilot before full.** Never expand a run that has not passed its pilot gate.
- **Clean audit before score.** Do not trust a result until provenance,
  coverage, and exclusion checks are clean.
- **Evidence over assertion.** Credit an effect only when the intervention
  reached the measured system; every metric carries a `source` path and a
  `kind`.
- **Run-status before verdict.** A failed harness is an infrastructure fact
  (`run_status: failed`), never a scientific finding.
- **Re-audit before spend.** A hypothesis resting on a dated premise re-audits
  the premise first.
- **Learning is an artifact.** The entity is the source of truth; durable
  lessons go to `_artifacts/self-learning.md`; workflow-structure changes go to
  `_artifacts/WORKFLOW-REFINE.md`.

## Executor Contract

See `EXECUTOR.md` (from the template) for the run-directory contract
(`meta.json`, `protocol.md`, `results.json`, `audit.json`, `logs/`,
`artifacts/`). **Not yet wired:** the command surface will be defined when
<gpu-host>'s runtime returns; until then `propose` may complete but `pilot`
holds.

## Workflow State

Workflow state is read by the first officer at boot. To view current state,
dispatch the first officer or run it directly:

```
spacedock claude
```

## Experiment Template

```yaml
---
title: <one-line name>
status: concept | hypothesis
kind: concept | hypothesis
source:
started:
completed:
verdict:
score:
worktree:
---

Brief description.

## Direction            (concepts)  — theme, dated rationale, constraints
## Hypothesis           (hypotheses) — falsifiable claim, single change
## Independent variable
## Held constant
## Target outcomes
## Acceptance criteria

Each AC names a property of the finished experiment and how it is verified —
a command output, a data file, a source-cited metric — something outside this
entity that can fail.

## Risk and validity notes
## Gatekeeper review
## Pilot result
## Run result
## Analysis
## Follow-up Routing
## Verdict
```

## Commit Discipline

- Commit status changes at dispatch and merge boundaries.
- Commit entity body updates when substantive.
- Run `scripts/ledger.py validate` before trusting state after any
  reorganization.
