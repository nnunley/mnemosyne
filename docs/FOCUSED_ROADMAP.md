# Focused Roadmap: Get Something Running ASAP

## 🎯 Goal: Playable Inference Demo in 2 Weeks

**Focus**: SmolLM → SEDD brain transplant with basic diffusion inference

## Week 1: Minimal Viable Brain Transplant

### Day 1-2: Basic Setup
```bash
# Target: Load SmolLM and create SEDD wrapper
kubectl apply -f k8s/inference/smollm-sedd-basic.yaml
```

**Tasks**:
- [ ] Load SmolLM2-135M weights
- [ ] Create minimal SEDD wrapper (freeze SmolLM, add basic diffusion head)
- [ ] Test forward pass works

**Success Criteria**: Model loads and generates embeddings

### Day 3-4: Basic Diffusion Loop
```python
# Target: Working diffusion denoising
for t in range(1000, 0, -1):
    noise_pred = model.diffusion_head(hidden_states)
    x = denoise_step(x, noise_pred, t)
```

**Tasks**:
- [ ] Implement simple noise schedule
- [ ] Add basic diffusion head to SmolLM
- [ ] Test denoising loop (even if output is garbage)

**Success Criteria**: Denoising loop runs without crashing

### Day 5-7: Training Loop
```python
# Target: Model actually learns something
loss = F.mse_loss(predicted_noise, actual_noise)
```

**Tasks**:
- [ ] Simple training script with synthetic data
- [ ] Track loss going down
- [ ] Save/load checkpoints

**Success Criteria**: Loss decreases over time

## Week 2: Make It Playable

### Day 8-10: Generation Interface
```python
# Target: Generate text from prompts
output = model.generate("The quick brown fox", max_length=50)
```

**Tasks**:
- [ ] Implement text generation function
- [ ] Add basic sampling strategies
- [ ] Test with various prompts

**Success Criteria**: Generates coherent (even if not perfect) text

### Day 11-12: Web Interface
```python
# Target: Simple web UI
@app.route('/generate', methods=['POST'])
def generate():
    prompt = request.json['prompt']
    return model.generate(prompt)
```

**Tasks**:
- [ ] Flask/FastAPI server
- [ ] Simple HTML interface
- [ ] Deploy on k8s cluster

**Success Criteria**: Can type prompt in browser, get generation back

### Day 13-14: Polish & Demo
**Tasks**:
- [ ] Add generation parameters (temperature, length)
- [ ] Compare with base SmolLM
- [ ] Document what works/doesn't work
- [ ] Prepare demo for others

**Success Criteria**: Ready to show working diffusion LM

## 🚫 What We're NOT Doing (For Now)

### Explicitly Out of Scope:
- ❌ Hierarchical diffusion (add later)
- ❌ Selective denoising (optimization)
- ❌ Infinite generation (scale-up feature)
- ❌ Parallel branches (complexity)
- ❌ Custom tokenizers (SmolLM's tokenizer is fine for demo)
- ❌ Multiple teachers (one teacher: SmolLM)
- ❌ Progressive elimination (keep it simple)
- ❌ TIM integration (future work)
- ❌ Memory consolidation (Titans can wait)
- ❌ PWA merging (optimization)

## 📋 Minimal Implementation Plan

### Core Files Needed:
```
models/
├── smollm_sedd.py          # Basic wrapper
├── diffusion_head.py       # Simple denoising head
└── training.py             # Minimal training loop

inference/
├── generator.py            # Text generation
└── server.py              # Web interface

k8s/
└── smollm-sedd-demo.yaml  # Deployment
```

### Technology Choices (Keep Simple):
- **Base Model**: SmolLM2-135M (smallest, fastest)
- **Tokenizer**: SmolLM's tokenizer (don't change)
- **Training Data**: Small subset (1M tokens max)
- **Diffusion**: Basic DDPM (no fancy schedules)
- **Interface**: Plain HTML + JavaScript
- **Deployment**: Single pod (no scaling complexity)

## 🎯 Success Metrics

### Week 1 Success:
- Model loads SmolLM weights ✓
- Diffusion head trains ✓
- Loss goes down ✓

### Week 2 Success:
- Generates text from prompts ✓
- Web interface works ✓
- Demonstrates diffusion vs autoregressive ✓

### Demo Quality Bar:
- "It works and shows the concept"
- Not "production ready"
- Not "better than GPT-4"
- Just "interesting and functional"

## 🔄 After Demo (Week 3+)

**Then** we can add the fancy features:
1. Custom tokenizer adaptation
2. Better training data
3. Hierarchical generation
4. Performance optimizations
5. TIM integration
6. Memory systems

## Implementation Priority

### P0 (Must Have):
- SmolLM weight loading
- Basic diffusion training
- Text generation
- Simple web UI

### P1 (Nice to Have):
- Comparison with base SmolLM
- Multiple sampling strategies
- Basic parameter tuning

### P2 (Future):
- Everything else we discussed

This roadmap gets you from "lots of ideas" to "working demo" in 2 weeks, then you can iterate from there!
