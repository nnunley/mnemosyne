# Project Mnemosyne 🌊

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


*Memory-Enhanced Diffusion Language Model with Test-Time Learning*

## Overview

Mnemosyne (pronounced "nem-AH-see-nee") is a state-of-the-art language model that combines:
- **Discrete diffusion** for parallel token generation
- **Neural memory** that learns and adapts during inference
- **Test-time learning** for continuous improvement
- **2M+ token context** handling through memory

Named after the Greek goddess of memory and mother of the nine Muses, Mnemosyne represents a new paradigm in language modeling where models don't just generate - they remember, learn, and improve with experience.

## Key Innovations

### 1. **Memory That Learns** (Titans)
- Neural memory system that updates during inference
- Surprise-based storage and retrieval
- Handles 2M+ token contexts efficiently

### 2. **Parallel Generation** (Mercury + SEDD)
- Generate hundreds of tokens simultaneously
- Score entropy diffusion for high quality
- 100-1000+ tokens/second on modern GPUs

### 3. **Efficient Architecture** (DeepSeek-V2 MLA)
- 93% smaller KV cache through latent attention
- Expert routing for specialized processing
- Scales to billions of parameters efficiently

### 4. **Enhanced Reasoning** (Neurosymbolic + Latent)
- Deep iterative reasoning in latent space
- Logical consistency through neurosymbolic integration
- No token expansion needed for complex reasoning

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Configure networking (auto-discovers Tailscale)
python scripts/setup_networking.py

# Deploy infrastructure
./scripts/deploy-ray-cluster.sh

# Run training
python scripts/train_mnemosyne.py --config configs/mnemosyne_balanced.yaml

# Generate text
python scripts/generate.py --model mnemosyne --prompt "Once upon a time"
```

## Architecture

```
Input Tokens
    ↓
Discrete Diffusion (SEDD)
    ↓
Latent Reasoning (Iterative Depth)
    ↓
Memory Check (Surprise Score)
    ↓
Store/Retrieve (Titans Memory)
    ↓
Parallel Generation (Mercury)
    ↓
Output Tokens
```

## Performance Targets

- **Perplexity**: 25-75% reduction vs standard transformers
- **Speed**: 100+ tokens/sec (M2), 500+ tokens/sec (GPU cluster)
- **Context**: 2M+ tokens through memory (vs 128K attention limit)
- **Reasoning**: 15x improvement on logical tasks

## Project Status

- ✅ Infrastructure setup complete
- ✅ Networking with Tailscale configured
- 🚧 Phase 1: Core diffusion implementation (In Progress)
- ⏳ Phase 2: Memory integration
- ⏳ Phase 3: Efficiency optimizations
- ⏳ Phase 4: Advanced reasoning

## Research Foundation

Based on 7 cutting-edge papers:
1. Mercury - Ultra-fast parallel generation
2. SEDD - Score entropy discrete diffusion
3. LLaDA - 8B masked diffusion model
4. Titans - Neural memory with test-time learning
5. Neurosymbolic - Enhanced logical reasoning
6. DeepSeek-V2 - Efficient MoE architecture
7. Latent Reasoning - Test-time compute scaling

## Team

Developed with ❤️ by the Mnemosyne team, honoring the goddess of memory in our quest to create AI that truly remembers and learns.

---

*"Memory is the mother of all wisdom" - Aeschylus*