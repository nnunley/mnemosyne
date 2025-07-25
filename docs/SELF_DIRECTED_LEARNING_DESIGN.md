# Self-Directed Learning System Design

## Vision
Create an AI system that learns continuously at inference time, like a child learning through exploration with gentle guidance from tutors.

## Architecture Overview

```
┌─────────────────────┐
│   User Interface    │
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  Curiosity Module   │ ← Drives exploration
├─────────────────────┤
│    Base Model       │ ← Your SEDD model
│   (SEDD/Titans)     │
├─────────────────────┤
│   Memory System     │ ← Experience storage
│ - Short-term        │
│ - Long-term         │
│ - Episodic          │
├─────────────────────┤
│   Local LLM Tutors  │ ← Supervision
│ - Safety            │
│ - Factuality        │
│ - Coherence         │
└─────────────────────┘
```

## Key Components

### 1. Base Model (Current Work)
- SEDD diffusion model with Titans memory
- Multilingual ByT5 tokenizer
- Trained on diverse data for good foundation

### 2. Curiosity-Driven Exploration
```python
class CuriosityModule:
    def __init__(self):
        self.uncertainty_estimator = BayesianNN()
        self.information_gain = InfoGainCalculator()

    def generate_exploration_query(self, memory_state):
        # Find areas of high uncertainty
        uncertain_topics = self.uncertainty_estimator.find_gaps(memory_state)

        # Generate questions that maximize learning
        return self.information_gain.optimize_query(uncertain_topics)
```

### 3. Local Tutor Ensemble
Using local models to avoid API restrictions:

```yaml
tutor_models:
  safety:
    model: "meta-llama/LlamaGuard-7b"
    role: "Ensure safe, appropriate responses"

  factuality:
    model: "mistralai/Mistral-7B-Instruct-v0.2"
    role: "Check factual accuracy"

  coherence:
    model: "microsoft/phi-2"
    role: "Evaluate language quality"

  teacher:
    model: "meta-llama/Llama-3.1-8B-Instruct"
    role: "Provide corrections and explanations"
```

### 4. Memory Architecture
Inspired by Titans but for continuous learning:

```python
class ExperienceMemory:
    def __init__(self, capacity=10000):
        self.short_term = deque(maxlen=1000)  # Recent context
        self.long_term = CompressedMemory(capacity)  # Patterns
        self.episodic = PriorityMemory()  # Important events

    def consolidate(self):
        """Sleep-like consolidation process"""
        # Extract patterns from short-term
        patterns = self.extract_patterns(self.short_term)
        # Compress and store in long-term
        self.long_term.integrate(patterns)
        # Keep important episodes
        self.episodic.add(self.select_important(self.short_term))
```

### 5. Continuous Learning Strategy

#### Phase 1: Foundation (Current)
- Train base SEDD model with good coverage
- Implement Titans memory for context

#### Phase 2: Inference-Time Learning
- Add experience buffer
- Implement tutor feedback loop
- Enable parameter updates with EWC

#### Phase 3: Self-Direction
- Add curiosity module
- Implement exploration strategies
- Enable autonomous learning goals

## Implementation Plan

### Step 1: Tutor System (Local LLMs)
```bash
# Deploy local tutor models
kubectl apply -f k8s/inference/local-llm-tutors.yaml
```

### Step 2: Memory Integration
```python
# Extend current Titans implementation
class ContinuousLearningMemory(TitansMemory):
    def __init__(self, base_model, memory_size=10000):
        super().__init__(memory_size)
        self.experience_buffer = []
        self.consolidation_period = 1000  # steps

    def learn_from_feedback(self, input, output, feedback):
        self.experience_buffer.append({
            'input': input,
            'output': output,
            'feedback': feedback,
            'timestamp': time.time()
        })

        if len(self.experience_buffer) >= self.consolidation_period:
            self.consolidate_learning()
```

### Step 3: Safe Online Updates
```python
# Elastic Weight Consolidation to prevent forgetting
class EWCLearner:
    def __init__(self, model):
        self.model = model
        self.fisher_matrix = self.compute_fisher()
        self.optimal_params = copy.deepcopy(model.state_dict())

    def update_with_protection(self, loss, importance=1000):
        # Add EWC penalty to prevent catastrophic forgetting
        ewc_loss = 0
        for name, param in self.model.named_parameters():
            if name in self.fisher_matrix:
                ewc_loss += (self.fisher_matrix[name] *
                           (param - self.optimal_params[name])**2).sum()

        total_loss = loss + importance * ewc_loss
        return total_loss
```

## Experimental Setup

### Test Environment
```yaml
# k8s/inference/self-directed-learner.yaml
apiVersion: v1
kind: Pod
metadata:
  name: self-directed-learner
spec:
  containers:
  - name: base-model
    image: sedd-model:latest
    resources:
      requests:
        nvidia.com/gpu: 1

  - name: llama-tutor
    image: ollama/ollama:latest
    command: ["ollama", "run", "llama3.1:8b"]

  - name: mistral-tutor
    image: ollama/ollama:latest
    command: ["ollama", "run", "mistral:7b"]

  - name: experience-db
    image: redis:latest
    # For storing experiences
```

### Metrics to Track
1. **Learning Efficiency**: How quickly it improves on tasks
2. **Retention**: Does it remember past learning?
3. **Generalization**: Can it apply learning to new contexts?
4. **Curiosity Quality**: Are its questions getting better?
5. **Safety**: Does it stay within bounds with tutoring?

## Ethical Considerations

1. **Bounded Exploration**: Tutors ensure safe exploration
2. **No Real User Data**: Only learns from synthetic/safe sources
3. **Transparent Learning**: Can explain what it learned and why
4. **Reversible Updates**: Can roll back problematic learning

## Next Steps

1. Complete current SEDD training
2. Deploy local LLM infrastructure (Ollama)
3. Implement basic tutor feedback system
4. Add experience memory to Titans
5. Test continuous learning in sandbox
6. Implement curiosity module
7. Evaluate self-directed learning

## Resources

- [Ollama](https://ollama.ai/) - Local LLM deployment
- [LlamaGuard](https://ai.meta.com/research/publications/llama-guard-llm-based-input-output-safeguard-for-human-ai-conversations/) - Safety tutor
- [EWC Paper](https://arxiv.org/abs/1612.00796) - Elastic Weight Consolidation
- [Curiosity-Driven Learning](https://arxiv.org/abs/1705.05363) - Exploration strategies
