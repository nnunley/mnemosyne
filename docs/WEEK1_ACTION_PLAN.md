# Week 1 Action Plan: Complete What We Started

## Executive Summary
We're 55% complete overall. Focus this week on finishing the 80% complete SEDD and activating the 75% complete Mnemosyne memory system.

## Day-by-Day Plan

### Monday: SEDD Completion Sprint
**Goal**: Finish the remaining 20% of SEDD implementation

#### Morning: Temperature Scaling
```python
# In src/models/sedd_losses.py, add:
def score_entropy_loss_with_temperature(self, scores, targets, t, temperature=0.8):
    """Add temperature scaling per paper"""
    scaled_scores = scores / temperature
    return self.base_score_entropy_loss(scaled_scores, targets, t)
```

#### Afternoon: Validate Against Benchmarks
```bash
# Run validation script
python scripts/validate_sedd.py \
  --compare-paper-results \
  --perplexity-target 10.0 \
  --temperature 0.8
```

### Tuesday: Mnemosyne Memory Activation
**Goal**: Scale from 100K to 1M+ tokens

#### Morning: Remove Context Limitations
```python
# In src/models/mnemosyne_memory.py:
# Change: max_size=100_000
# To: max_size=2_000_000

# Test with increasing sizes:
python scripts/test_memory_scale.py --sizes 100k,500k,1M,2M
```

#### Afternoon: Integrate with Training Loop
```python
# In train.py, add:
if args.use_mnemosyne:
    memory = MnemosyneMemory(max_size=args.context_size)
    model = SEDDWithMemory(sedd_model, memory)
```

### Wednesday: Mercury Speed Boost
**Goal**: Improve from 40 to 100+ tokens/sec

#### Morning: Implement Coarse Generation
```python
# In src/models/mercury_foundation.py, add:
def coarse_generate(self, prompt, steps=10):
    """Fast generation with fewer steps"""
    # Use existing MercuryEncoder/Decoder
    return self.generate_with_steps(prompt, steps)
```

#### Afternoon: Benchmark Improvements
```bash
# Measure current vs improved
python scripts/benchmark_mercury.py \
  --baseline \
  --coarse-steps 10 \
  --fine-steps 50
```

### Thursday: Neurosymbolic Integration
**Goal**: Connect the 60% complete module to SEDD

#### Morning: Create Integration Layer
```python
# New file: src/models/sedd_with_reasoning.py
class SEDDWithReasoning(nn.Module):
    def __init__(self, sedd_model, reasoning_module):
        self.sedd = sedd_model
        self.reasoning = reasoning_module  # Already implemented!

    def forward(self, x, timesteps):
        # Get SEDD embeddings
        embeddings = self.sedd.get_embeddings(x, timesteps)
        # Add reasoning
        enhanced = self.reasoning(embeddings)
        # Continue SEDD forward
        return self.sedd.decode(enhanced, timesteps)
```

#### Afternoon: Validate Integration
```bash
python test_neurosymbolic_integration.py \
  --baseline-perplexity \
  --enhanced-perplexity \
  --expected-improvement 0.886  # 88.6% from paper
```

### Friday: TTRL Foundation
**Goal**: Create basic TTRL implementation

#### Morning: Implement Core TTRL
```python
# New file: src/models/ttrl.py
class BasicTTRL:
    def __init__(self, model, reward_threshold=0.5):
        self.model = model
        self.threshold = reward_threshold

    def test_time_update(self, prompt):
        # Generate 8 completions
        completions = [self.model.generate(prompt) for _ in range(8)]

        # Majority voting
        most_common = Counter(completions).most_common(1)[0]
        reward = most_common[1] / 8.0  # Agreement rate

        if reward < self.threshold:
            # Basic gradient update
            self.update_model(completions, reward)

        return most_common[0]
```

#### Afternoon: Integration Testing
```bash
# Test TTRL with existing model
python test_ttrl.py \
  --model checkpoint/sedd_best.pt \
  --prompts data/test_prompts.txt \
  --measure-improvement
```

## Week 1 Deliverables

### Must Complete
1. ✅ SEDD 100% complete with temperature scaling
2. ✅ Mnemosyne handling 1M+ tokens
3. ✅ Mercury at 100+ tokens/sec
4. ✅ Neurosymbolic integrated with SEDD

### Should Complete
1. ⏳ Basic TTRL implementation
2. ⏳ All components integrated in training
3. ⏳ Benchmarks showing improvements

### Nice to Have
1. 📋 Start LLaDA research
2. 📋 DeepSeek-V2 MLA design
3. 📋 Production deployment plan

## Success Metrics for Week 1

| Metric | Current | Target | Stretch |
|--------|---------|--------|---------|
| SEDD Completion | 80% | 100% | Optimized |
| Memory Context | 100K | 1M | 2M |
| Generation Speed | 40 tps | 100 tps | 200 tps |
| Integrations | 0 | 3 | 5 |
| Perplexity | ~50 | <30 | <20 |

## Daily Standup Template

```markdown
## Day X Standup

### Completed Yesterday
- [ ] Task 1
- [ ] Task 2

### Today's Goals
- [ ] Task 1
- [ ] Task 2

### Blockers
- None / List any

### Metrics
- Perplexity: XX
- Speed: XX tps
- Memory: XX tokens
```

## Quick Commands

```bash
# Monday: Complete SEDD
cd /home/user/development/diffusion_model
python scripts/complete_sedd_temperature.py

# Tuesday: Scale Mnemosyne
python scripts/scale_mnemosyne_memory.py --target 1M

# Wednesday: Boost Mercury
python scripts/optimize_mercury_speed.py --target 100

# Thursday: Integrate Neurosymbolic
python scripts/integrate_neurosymbolic.py

# Friday: Implement TTRL
python scripts/implement_basic_ttrl.py
```

## End of Week 1 Checkpoint

By Friday evening, we should have:
1. **Working System**: SEDD + Mnemosyne + Mercury + Neurosymbolic
2. **Improved Metrics**: <30 perplexity, 100+ tps, 1M+ context
3. **Clear Path**: Ready for Week 2 production push

Remember: We're building on 55% existing code. Focus on completion over perfection!
