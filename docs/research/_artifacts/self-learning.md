# Self-Learning Log

One line per concluded hypothesis. The entity body is the source of truth; this
file is the scannable index of portable lessons.

## Concluded Experiments

- **exp0003 - REJECTED.** Hardcoded step constants and inference-only measurement (torch.no_grad()) fabricated speedup metrics across all three claims (3.67×, 2.0×, 0.82×). Lesson: verify the harness actually measured the quantity claimed (step counts must derive from algorithm state, training steps require backprop) before adjudicating contradictory numbers—measurement theater can be more coherent than reality but is still theater. See exp0003 Verdict section for mechanism audit.
