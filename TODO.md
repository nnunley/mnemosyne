# Mercury Diffusion Model - TODO List

## Current Status: TDD Phase 1 - Core Components

### ✅ Completed
- [x] Download and analyze paper from arxiv.org/pdf/2506.17298
- [x] Create docs directory and save paper documentation
- [x] Create design document with TDD approach
- [x] Set up basic project structure
- [x] NoiseSchedule TDD Cycle Complete:
  - [x] RED: Write failing tests for linear schedule
  - [x] GREEN: Implement minimal linear schedule
  - [x] REFACTOR: Add cosine schedule with tests (14/14 tests passing)

### 🔄 In Progress
- [ ] **Current**: Start next TDD component - Transformer backbone
  - Location: `src/models/transformer.py` (to be created)
  - Tests: `tests/unit/test_transformer.py` (to be created)
  - Status: Ready to begin RED phase for transformer

### 📋 Next Steps (TDD Cycle)
1. **RED Phase**: Write failing tests for Transformer backbone
2. **GREEN Phase**: Implement minimal Transformer to pass tests
3. **REFACTOR Phase**: Improve Transformer implementation
4. **Repeat TDD Cycle**: Continue with Mercury model class

### 📦 Components Remaining
- [ ] Transformer backbone (minimal implementation)
- [ ] Mercury diffusion model (main class)
- [ ] Training pipeline (basic version)
- [ ] Sampling/generation (simple implementation)
- [ ] Dataset loading (small Python code dataset)

### 🎯 Current Focus
Following KISS/YAGNI principles:
- Start with linear noise schedule only
- Minimal transformer implementation
- Simple training loop
- Basic sampling algorithm

### 💾 Key Files
- Design Document: `docs/design_document.md`
- Main Implementation: `src/models/`
- Tests: `tests/unit/`
- Paper: `docs/paper.pdf`

### 🚀 Next Session Resume Point
**Resume from**: Writing failing tests for Transformer backbone
**Current Status**: NoiseSchedule complete (14/14 tests passing)
**Next File**: `tests/unit/test_transformer.py` (to be created)
**TDD Phase**: RED (write failing tests for Transformer)