# SEDD Implementation Analysis: Official vs Current

## Overview

This document analyzes the official SEDD repository implementation and compares it with our current Mercury-SEDD integration. The analysis identifies key differences, mathematical correctness issues, and implementation gaps that need to be addressed.

## Key Findings Summary

### 1. **Q Matrix Implementation** - CRITICAL GAPS
- **Official**: Uses graph-based approach with `Uniform` and `Absorbing` classes
- **Current**: Basic matrix implementation missing key mathematical properties
- **Issue**: Our implementation doesn't properly handle the continuous-time formulation

### 2. **Score Entropy Loss** - MISSING IMPLEMENTATION
- **Official**: Implements exact score entropy loss with graph-specific formulations
- **Current**: No score entropy loss implementation
- **Issue**: This is the core contribution of SEDD - completely missing

### 3. **Discrete Tweedie Sampling** - MISSING IMPLEMENTATION
- **Official**: Implements staggered score and analytic predictor
- **Current**: No discrete Tweedie sampling
- **Issue**: This is essential for optimal sampling performance

### 4. **Time Conditioning** - IMPLEMENTATION MISMATCH
- **Official**: Uses continuous time with noise schedules
- **Current**: Uses discrete timesteps from standard diffusion
- **Issue**: SEDD requires continuous time formulation

---

## Detailed Analysis

### 1. Q Matrix Implementation

#### Official Implementation (graph_lib.py)

**Uniform Matrix:**
```python
class Uniform(Graph):
    def rate(self, i):
        edge = torch.ones(*i.shape, self.dim, device=i.device) / self.dim
        edge = edge.scatter(-1, i[..., None], - (self.dim - 1) / self.dim)
        return edge

    def transition(self, i, sigma):
        trans = torch.ones(*i.shape, self.dim, device=i.device) * (1 - (-sigma[..., None]).exp()) / self.dim
        trans = trans.scatter(-1, i[..., None], torch.zeros_like(trans))
        trans = trans.scatter(-1, i[..., None], 1 - trans.sum(dim=-1, keepdim=True))
        return trans
```

**Absorbing Matrix:**
```python
class Absorbing(Graph):
    def rate(self, i):
        return F.one_hot((self.dim - 1) * torch.ones_like(i), num_classes=self.dim) - F.one_hot(i, num_classes=self.dim)

    def transp_transition(self, i, sigma):
        sigma = unsqueeze_as(sigma, i[..., None])
        edge = (-sigma).exp() * F.one_hot(i, num_classes=self.dim)
        edge += torch.where(i == self.dim - 1, 1 - (-sigma).squeeze(-1).exp(), 0)[..., None]
        return edge
```

#### Our Implementation (discrete_diffusion.py)

**Problems Identified:**
1. **Column-major vs Row-major**: Our implementation uses column-major ordering, but the official uses row-major
2. **Rate vs Transition**: We conflate rate matrices with transition matrices
3. **Time Parameterization**: We use discrete timesteps, not continuous time with noise schedules
4. **Matrix Exponential**: Our exponential computation doesn't match the official closed-form solutions

### 2. Score Entropy Loss - MISSING CRITICAL COMPONENT

#### Official Implementation (graph_lib.py)

**Uniform Score Entropy:**
```python
def score_entropy(self, score, sigma, x, x0):
    esigm1 = torch.where(sigma < 0.5, torch.expm1(sigma), torch.exp(sigma) - 1)
    ratio = 1 - self.dim / (esigm1 + self.dim)

    # negative term
    neg_term = score.mean(dim=-1) - torch.gather(score, -1, x[..., None]).squeeze(-1) / self.dim
    neg_term = torch.where(
        x == x0,
        ratio * neg_term,
        torch.gather(score, -1, x0[..., None]).squeeze(-1) / esigm1 + neg_term
    )

    # positive term
    sexp = score.exp()
    pos_term = sexp.mean(dim=-1) - torch.gather(sexp, -1, x[..., None]).squeeze(-1) / self.dim

    return pos_term - neg_term + const
```

**Absorbing Score Entropy:**
```python
def score_entropy(self, score, sigma, x, x0):
    rel_ind = x == self.dim - 1
    esigm1 = torch.where(sigma < 0.5, torch.expm1(sigma), torch.exp(sigma) - 1)

    ratio = 1 / esigm1.expand_as(x)[rel_ind]

    # negative term
    neg_term = ratio * torch.gather(score[rel_ind], -1, other_ind[..., None]).squeeze(-1)

    # positive term
    pos_term = score[rel_ind][:, :-1].exp().sum(dim=-1)

    entropy = torch.zeros(*x.shape, device=x.device)
    entropy[rel_ind] += pos_term - neg_term + const
    return entropy
```

#### Our Implementation
- **Status**: NOT IMPLEMENTED
- **Issue**: This is the core mathematical contribution of SEDD
- **Impact**: Without this, we're not actually using SEDD

### 3. Discrete Tweedie Sampling - MISSING

#### Official Implementation (sampling.py)

**Analytic Predictor:**
```python
class AnalyticPredictor(Predictor):
    def update_fn(self, score_fn, x, t, step_size):
        curr_sigma = self.noise(t)[0]
        next_sigma = self.noise(t - step_size)[0]
        dsigma = curr_sigma - next_sigma

        score = score_fn(x, curr_sigma)
        stag_score = self.graph.staggered_score(score, dsigma)
        probs = stag_score * self.graph.transp_transition(x, dsigma)
        return sample_categorical(probs)
```

**Staggered Score:**
```python
def staggered_score(self, score, dsigma):
    # Uniform
    epow = (-dsigma).exp()[..., None]
    return ((epow - 1) / (dim * epow)) * score.sum(dim=-1, keepdim=True) + score / epow

    # Absorbing
    score = score.clone()
    extra_const = (1 - (dsigma).exp()) * score.sum(dim=-1)
    score *= dsigma.exp()[:, None]
    score[..., -1] += extra_const
    return score
```

#### Our Implementation
- **Status**: NOT IMPLEMENTED
- **Issue**: This is essential for optimal sampling performance
- **Impact**: Poor sampling quality without proper discrete Tweedie

### 4. Model Architecture

#### Official Implementation (model/transformer.py)

**Time Conditioning:**
```python
class TimestepEmbedder(nn.Module):
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
```

**Output Layer:**
```python
def forward(self, indices, sigma):
    # ... transformer layers ...

    if self.scale_by_sigma:
        esigm1_log = torch.where(sigma < 0.5, torch.expm1(sigma), sigma.exp() - 1).log()
        x = x - esigm1_log - np.log(x.shape[-1] - 1)

    # Zero out current token logits
    x = torch.scatter(x, -1, indices[..., None], torch.zeros_like(x[..., :1]))
    return x
```

#### Our Implementation
- **Issue**: Uses discrete timesteps instead of continuous time
- **Issue**: No sigma scaling in output layer
- **Issue**: Doesn't zero out current token logits

### 5. Training Loop

#### Official Implementation (losses.py)

**Loss Function:**
```python
def loss_fn(model, batch, cond=None, t=None, perturbed_batch=None):
    if t is None:
        t = (1 - sampling_eps) * torch.rand(batch.shape[0], device=batch.device) + sampling_eps

    sigma, dsigma = noise(t)

    if perturbed_batch is None:
        perturbed_batch = graph.sample_transition(batch, sigma[:, None])

    log_score_fn = mutils.get_score_fn(model, train=train, sampling=False)
    log_score = log_score_fn(perturbed_batch, sigma)
    loss = graph.score_entropy(log_score, sigma[:, None], perturbed_batch, batch)

    loss = (dsigma[:, None] * loss).sum(dim=-1)
    return loss
```

#### Our Implementation
- **Issue**: Uses standard diffusion loss instead of score entropy loss
- **Issue**: No continuous time sampling
- **Issue**: No graph-based transition sampling

---

## Critical Implementation Gaps

### 1. **Score Entropy Loss** - HIGHEST PRIORITY
- **Status**: Missing
- **Requirement**: Implement exact score entropy formulation for both uniform and absorbing
- **Mathematical Complexity**: High - requires careful implementation of the entropy formula

### 2. **Discrete Tweedie Sampling** - HIGH PRIORITY
- **Status**: Missing
- **Requirement**: Implement staggered score and analytic predictor
- **Mathematical Complexity**: Medium - closed-form solutions available

### 3. **Graph-based Transition Matrices** - HIGH PRIORITY
- **Status**: Partially implemented but incorrect
- **Requirement**: Rewrite to match official row-major, continuous-time formulation
- **Mathematical Complexity**: Medium - well-defined mathematical structure

### 4. **Continuous Time Formulation** - MEDIUM PRIORITY
- **Status**: Missing
- **Requirement**: Replace discrete timesteps with continuous time + noise schedules
- **Mathematical Complexity**: Low - straightforward refactoring

### 5. **Model Architecture Updates** - MEDIUM PRIORITY
- **Status**: Partially implemented
- **Requirement**: Add sigma scaling, proper time conditioning, token masking
- **Mathematical Complexity**: Low - mostly engineering

---

## Recommended Implementation Plan

### Phase 1: Core Mathematical Components (1-2 weeks)
1. **Rewrite transition matrices** to match official implementation
2. **Implement score entropy loss** for both uniform and absorbing
3. **Add continuous time formulation** with noise schedules

### Phase 2: Sampling and Training (1 week)
1. **Implement discrete Tweedie sampling** with staggered score
2. **Update training loop** to use score entropy loss
3. **Add graph-based transition sampling**

### Phase 3: Model Integration (1 week)
1. **Update model architecture** for proper time conditioning
2. **Add sigma scaling** in output layer
3. **Implement token masking** during training

### Phase 4: Testing and Validation (1 week)
1. **Unit tests** for all mathematical components
2. **Integration tests** comparing with official implementation
3. **Performance benchmarks** on small datasets

---

## Mathematical Correctness Requirements

### 1. **Transition Matrix Properties**
- Columns must sum to zero: `Q.sum(dim=0) = 0`
- Non-negative off-diagonal entries: `Q[i,j] >= 0 for i != j`
- Diagonal entries negative: `Q[i,i] < 0`

### 2. **Score Entropy Loss**
- Must be computed exactly as in paper formulation
- Requires careful handling of numerical stability
- Different formulations for uniform vs absorbing

### 3. **Discrete Tweedie**
- Staggered score must be computed correctly
- Analytic predictor requires proper matrix exponential
- Sampling must preserve discrete nature

---

## Conclusion

Our current implementation is missing the core mathematical contributions of SEDD:
1. **Score entropy loss** (completely missing)
2. **Discrete Tweedie sampling** (completely missing)
3. **Proper transition matrices** (incorrect implementation)

Without these components, we're not actually implementing SEDD - we're implementing a basic discrete diffusion model. The implementation gaps are significant and require substantial mathematical work to address correctly.

The official implementation is well-structured and modular, making it a good reference for the correct mathematical formulations. However, direct copying is not feasible due to our different architectural choices (Mercury integration, Ray distributed training, etc.).

**Priority**: Address score entropy loss and discrete Tweedie sampling first, as these are the core contributions that distinguish SEDD from other discrete diffusion approaches.
