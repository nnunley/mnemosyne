# Self-Directed Learning System V2
## Building on Titans Memory & TTRL

## What We Already Have

### 1. Titans Memory Architecture
- Learned memory operations (not just storage)
- Cross-layer memory sharing
- Neural memory controllers
- Persistent memory across sequences

### 2. TTRL (Time-Travel Reinforcement Learning)
- Surprise-based memory updates
- Bidirectional learning (past affects future, future affects past)
- 1B token surprise memory implementation
- Proven effectiveness on long sequences

## The Insight: From Training to Living

Your existing architecture is already close to a "living" system! We just need to:
1. Keep memory persistent across inference sessions
2. Add local LLM tutors for feedback
3. Enable online weight updates using TTRL's surprise mechanism

## Minimal Architecture Extension

```python
class SelfDirectedTitansLearner:
    def __init__(self, checkpoint_path):
        # Load your trained model with Titans + TTRL
        self.model = load_titans_ttrl_model(checkpoint_path)

        # Key addition: Persistent memory across sessions
        self.persistent_memory = PersistentTitansMemory(
            base_memory=self.model.memory_module,
            storage_path="/fast/living_memory"
        )

        # Local tutors (lightweight)
        self.safety_check = LocalSafetyModel()  # Small 1B model
        self.curiosity = TTRLCuriosityModule()  # Uses surprise!

    def live_interaction(self, user_input):
        # 1. Normal forward pass with persistent memory
        with torch.no_grad():
            output = self.model(
                user_input,
                memory=self.persistent_memory.load_recent()
            )

        # 2. Measure surprise (already in TTRL!)
        surprise = self.model.ttrl_module.compute_surprise(
            predicted=output,
            actual=user_input  # In self-supervised setup
        )

        # 3. Update memory if surprising (TTRL mechanism)
        if surprise > self.model.surprise_threshold:
            # This is already implemented in TTRL!
            memory_update = self.model.ttrl_module.backward_update(
                surprise_signal=surprise
            )
            self.persistent_memory.update(memory_update)

        # 4. Curiosity-driven next query (using surprise gradients)
        if self.should_explore():
            next_query = self.curiosity.generate_from_surprise_gradient(
                self.persistent_memory.get_high_surprise_regions()
            )

        return output, surprise, next_query
```

## Key Insight: TTRL IS Already Self-Directed Learning!

TTRL's surprise mechanism is essentially curiosity-driven learning:
- High surprise = "I didn't expect that" = Learning opportunity
- Backward memory updates = "Let me reconsider what I know"
- Bidirectional learning = "Past and future inform each other"

We just need to make it LIVE!

## Implementation: Living Memory System

### Step 1: Persistent Memory Storage
```python
class PersistentTitansMemory:
    """Extends Titans memory to persist across sessions"""

    def __init__(self, base_memory, storage_path):
        self.base_memory = base_memory
        self.storage = LMDBStorage(storage_path)  # Fast key-value store
        self.session_id = str(uuid.uuid4())

    def checkpoint(self):
        """Save memory state periodically"""
        memory_state = {
            'banks': self.base_memory.memory_banks.detach().cpu(),
            'controllers': self.base_memory.controllers.state_dict(),
            'surprise_history': self.surprise_buffer,
            'timestamp': time.time()
        }
        self.storage.put(f"checkpoint_{time.time()}", memory_state)

    def load_context_window(self, num_recent=1000):
        """Load relevant memories for current interaction"""
        # Use surprise scores to prioritize what to load
        high_surprise_memories = self.storage.query_by_surprise(top_k=100)
        recent_memories = self.storage.get_recent(num_recent)

        # Merge using Titans memory operations
        return self.base_memory.merge_memories(
            high_surprise_memories,
            recent_memories
        )
```

### Step 2: Minimal Tutor System
```yaml
# Just need ONE local model for safety/guidance
apiVersion: v1
kind: StatefulSet
metadata:
  name: living-titans-system
spec:
  template:
    spec:
      containers:
      - name: titans-learner
        image: titans-ttrl:latest
        volumeMounts:
        - name: living-memory
          mountPath: /fast/living_memory

      - name: local-tutor
        image: ollama/ollama:latest
        command:
        - ollama
        - run
        - phi-3:mini  # 3.8B model, runs fast
        env:
        - name: OLLAMA_MODELS
          value: /models

      volumes:
      - name: living-memory
        persistentVolumeClaim:
          claimName: titans-living-memory
```

### Step 3: Online Learning with EWC + TTRL
```python
class OnlineTTRLUpdater:
    """Safe online updates using TTRL's surprise + EWC"""

    def __init__(self, model):
        self.model = model
        self.fisher_info = self.estimate_fisher()  # For EWC
        self.surprise_threshold = 0.7  # High surprise only

    def safe_update(self, batch, tutor_feedback):
        # Only update on high-surprise + positive feedback
        surprise = self.model.compute_surprise(batch)

        if surprise > self.surprise_threshold and tutor_feedback.is_good:
            # Compute gradient with EWC protection
            loss = self.model.ttrl_loss(batch)
            ewc_penalty = self.compute_ewc_penalty()
            total_loss = loss + 0.1 * ewc_penalty

            # Small learning rate for safety
            with torch.enable_grad():
                total_loss.backward()
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
                self.optimizer.step()

            # Update persistent memory
            self.model.memory_module.consolidate()
```

## Deployment Strategy

### Phase 1: Living Memory (No Weight Updates)
- Deploy current model with persistent memory
- Let it accumulate experiences
- Monitor surprise patterns

### Phase 2: Guided Exploration
- Add single local tutor (Phi-3 mini)
- Enable curiosity-driven queries
- Still no weight updates

### Phase 3: Cautious Online Learning
- Enable weight updates on high-surprise + good feedback
- Use tiny learning rate (1e-6)
- Monitor for degradation

## Why This Works

1. **Titans Memory** = Working memory for context
2. **TTRL Surprise** = Natural curiosity signal
3. **Persistent Storage** = Long-term memory
4. **Local Tutor** = Safety bounds
5. **EWC** = Prevents forgetting

## Simple First Experiment

```python
# test_living_titans.py
def test_living_system():
    # Load your trained model
    model = load_checkpoint("/fast/checkpoints/titans_ttrl_final.pt")

    # Create living version
    living_model = SelfDirectedTitansLearner(model)

    # Simulate child-like learning
    prompts = [
        "What is 2+2?",
        "What is 2+3?",
        "What is 20+30?",  # Generalization test
    ]

    for prompt in prompts:
        response, surprise, curiosity = living_model.interact(prompt)
        print(f"Q: {prompt}")
        print(f"A: {response}")
        print(f"Surprise: {surprise:.3f}")
        print(f"Curiosity asks: {curiosity}\n")

    # Check if it learned patterns
    print("Memory analysis:", living_model.analyze_learned_patterns())
```

## Next Steps

1. **Modify current training** to save memory checkpoints
2. **Create memory persistence layer** (LMDB or Redis)
3. **Deploy Phi-3 mini** as local tutor (only 3.8B params)
4. **Test living memory** without weight updates first
5. **Add cautious online learning** if memory alone shows promise

The beauty is that TTRL already gives you curiosity (surprise) and Titans gives you memory - you're 80% there!
