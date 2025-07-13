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
- [x] Transformer TDD Cycle Complete:
  - [x] RED: Write failing tests for transformer backbone
  - [x] GREEN: Implement minimal transformer with timestep conditioning (14/14 tests passing)
- [x] MercuryModel TDD Cycle Complete:
  - [x] RED: Write failing tests for main model class
  - [x] GREEN: Implement main model combining NoiseSchedule + Transformer (14/14 tests passing)

### 🔄 In Progress
- [ ] **Current**: Deploy updated Docker image with wandb/tensorboard support
  - Components: Enhanced metrics collection with wandb and tensorboard
  - Status: Building Docker image with monitoring dependencies

### 📋 Next Steps (TDD Cycle)
1. **Run training with monitoring**: Start training with enhanced metrics collection
2. **Investigate SeaweedFS for blob storage**: Research SeaweedFS as alternative to MinIO
   - URL: https://github.com/seaweedfs/seaweedfs
   - Potential benefits: Better performance, scalability, and simplicity
3. **Integration Testing**: End-to-end training validation
4. **Generation Testing**: Sample generation and quality evaluation

### 📦 Components Remaining
- [x] ~~Transformer backbone~~ (COMPLETE - 14/14 tests passing)
- [x] ~~Mercury diffusion model~~ (COMPLETE - 14/14 tests passing)
- [ ] Training pipeline (basic version)
- [ ] Sampling/generation (simple implementation - basic version in main model)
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
**Resume from**: Training infrastructure or dataset preparation
**Current Status**: Core model architecture complete (42/42 tests passing)
**Components**: NoiseSchedule + Transformer + MercuryModel all implemented
**TDD Phase**: Ready for training pipeline implementation
