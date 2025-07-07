# Mercury Diffusion Model - TODO List

## Current Status: TDD Phase 1 - Core Components

### ✅ Completed
- [x] Download and analyze paper from arxiv.org/pdf/2506.17298
- [x] Create docs directory and save paper documentation
- [x] Create design document with TDD approach
- [x] Set up basic project structure
- [x] Create first failing test for NoiseSchedule (RED phase)

### 🔄 In Progress
- [ ] **Current**: Implement NoiseSchedule class (GREEN phase)
  - Location: `src/models/diffusion.py`
  - Tests: `tests/unit/test_diffusion_schedule.py`
  - Status: Tests written, ready to implement minimal passing code

### 📋 Next Steps (TDD Cycle)
1. **GREEN Phase**: Implement minimal NoiseSchedule to pass tests
2. **REFACTOR Phase**: Improve NoiseSchedule implementation
3. **Next Component**: Write failing tests for Transformer
4. **Repeat TDD Cycle**: Continue with remaining components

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
**Resume from**: Implementing NoiseSchedule class in `src/models/diffusion.py`
**Current Test File**: `tests/unit/test_diffusion_schedule.py`
**TDD Phase**: GREEN (make failing tests pass)