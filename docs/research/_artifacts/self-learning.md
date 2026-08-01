# Self-Learning Log

One line per concluded hypothesis. The entity body is the source of truth; this
file is the scannable index of portable lessons.

## Concluded Experiments

- **exp0003 - REJECTED.** Hardcoded step constants and inference-only measurement (torch.no_grad()) fabricated speedup metrics across all three claims (3.67×, 2.0×, 0.82×). Lesson: verify the harness actually measured the quantity claimed (step counts must derive from algorithm state, training steps require backprop) before adjudicating contradictory numbers—measurement theater can be more coherent than reality but is still theater. See exp0003 Verdict section for mechanism audit.
- **exp0007 - PASSED.** The 2024 assumption that agentic training data is scarce has been invalidated by 2026 public dataset availability; eight datasets totaling 10K–1M+ examples now exist with permissive licenses and trainability on 12–24GB GPUs. Lesson: commodity assumptions in foundational hypotheses should be re-audited annually against the current landscape—a three-year-old scarcity can become abundant supply before the assumption is questioned.
