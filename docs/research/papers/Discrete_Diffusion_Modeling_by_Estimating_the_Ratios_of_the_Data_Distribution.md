# Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


Aaron Lou¹, Chenlin Meng¹², Stefano Ermon¹

¹Stanford University ²Pika Labs
Correspondence to: Aaron Lou <aaronlou@stanford.edu>

## Abstract

Despite their groundbreaking performance for many generative modeling tasks, diffusion models have fallen short on discrete data domains such as natural language. Crucially, standard diffusion models rely on the well-established theory of score matching, but efforts to generalize this to discrete structures have not yielded the same empirical gains. In this work, we bridge this gap by proposing score entropy, a novel loss that naturally extends score matching to discrete spaces, integrates seamlessly to build discrete diffusion models, and significantly boosts performance. Experimentally, we test our Score Entropy Discrete Diffusion models (SEDD) on standard language modeling tasks. For comparable model sizes, SEDD beats existing language diffusion paradigms (reducing perplexity by 25-75%) and is competitive with autoregressive models, in particular outperforming GPT-2. Furthermore, compared to autoregressive models, SEDD generates faithful text without requiring distribution annealing techniques like temperature scaling (around 6-8× better generative perplexity than un-annealed GPT-2), can trade compute and quality (similar quality with 32× fewer network evaluations), and enables controllable infilling (matching nucleus sampling quality while enabling other strategies besides left to right prompting).

[Open source code available at github.com/louaaron/Score-Entropy-Discrete-Diffusion]

## 1. Introduction

Many recent advances in deep learning have centered around generative modeling. Here, a model learns how to generate novel samples from unstructured data. With the powerful capabilities of modern neural networks, these "generative AI" systems have developed unparalleled capabilities, such as creating images given only text and answering complex questions.

The crucial part for any deep generative model is the probabilistic modeling technique. For discrete data such as natural language, autoregressive modeling—arguably the simplest modeling type since it derives from the probabilistic chain rule—has remained the only competitive method for decades. Although modern autoregressive transformers have produced stunning results, there are limits. For example, the sequential sampling of tokens is slow, hard to control, and often degrades without distribution annealing techniques like nucleus sampling.

To alleviate these issues, researchers have sought alternative approaches to generating text data. In particular, inspired by their success in the image domain, many works have extended diffusion models to language domains. Yet, despite considerable effort, no such approach yet rivals autoregressive modeling, as they are not competitive on likelihoods, are slower to sample from, and do not generate comparable samples without resorting to heavy annealing and empirical alterations.

In our work, we challenge the longstanding dominance of autoregressive models by introducing Score Entropy Discrete Diffusion models (SEDD). SEDD parameterizes a reverse discrete diffusion process using the ratios of the data distribution. These are learned using score entropy, a novel loss that is analogous to score matching for standard diffusion models and results in several empirical benefits:

1. On core language modeling tasks, SEDD outperforms all existing language diffusion models by large margins and is competitive with autoregressive models of the same size (beating GPT-2 on its zero-shot perplexity tasks).

2. SEDD generates high quality unconditional samples and enables one to naturally trade off compute for quality. When measuring the generative perplexity (given by large models) of unconditional and un-annealed samples from similarly sized models, SEDD beats GPT-2 by 6-8× and can match performance using 32× fewer function evaluations.

3. By directly parameterizing probability ratios, SEDD is highly controllable. In particular, one can prompt SEDD from arbitrary positions without specialized training. For both standard (left to right) and infilling, SEDD outperforms language diffusion models and is comparable with autoregressive models with nucleus sampling (as measured by MAUVE score).

## 2. Preliminaries

### 2.1. Discrete Diffusion Processes

We will be modeling probability distributions over a finite support X = {1, ..., N}. As the support is discrete, note that our probability distributions can be represented by probability mass vectors p ∈ R^N that are positive and sum to 1. To define a discrete diffusion process, we evolve a family of distributions p_t ∈ R^N according to the a continuous time Markov process given by a linear ordinary differential equation:

```
dp_t/dt = Q_t p_t,    p_0 ≈ p_data
```

Here, Q_t are the diffusion matrices R^(N×N) and have non-negative non-diagonal entries and columns which sum to zero. Generally, Q_t are simple (e.g. a simple scalar factor Q_t = σ(t)Q) so p_t approaches a limiting distribution p_∞ as t → ∞.

The samples are defined by transition densities which come from the columns of Q_t:

```
p(x_{t+Δt} = y | x_t = x) = δ_{xy} + Q_t(y, x)Δt + O(Δt²)
```

Finally, this process has a well known reversal given by another diffusion matrix Q̄_t:

```
dp_{T−t}/dt = Q̄_{T−t} p_{T−t}
Q̄_t(y, x) = p_t(y)/p_t(x) * Q_t(x, y)
Q̄_t(x, x) = −∑_{y≠x} Q̄_t(y, x)
```

This reverse process is analogous to the time reversal for typical diffusion processes on R^n, with the ratios p_t(y)/p_t(x) (which are collectively known as the concrete score) generalizing the typical score function ∇_x log p_t.

### 2.2. Discrete Diffusion Models

The goal of a discrete diffusion model is to construct the aforementioned reverse process by learning the ratios p_t(y)/p_t(x). Unlike the continuous diffusion case, which has settled around the theoretical framework given by score matching, there currently exist many competing methods for learning discrete diffusion models.

## 3. Score Entropy Discrete Diffusion Models

In this section, we introduce score entropy. Similar to concrete score matching, we learn the collected concrete score s_θ(x, t) ≈ [p_t(y)/p_t(x)]_{y≠x}. We design the score entropy loss to incorporate the fact that these ratios are positive and evolve under a discrete diffusion.

### Definition 3.1. Score Entropy

The score entropy L_SE for a distribution p, weights w_{xy} ≥ 0 and a score network s_θ(x)_y is:

```
E_{x∼p} [∑_{y≠x} w_{xy} (s_θ(x)_y − p(y)/p(x) log s_θ(x)_y + K(p(y)/p(x)))]
```

where K(a) = a(log a − 1) is a normalizing constant function that ensures that L_SE ≥ 0.

### 3.1. Score Entropy Properties

First, score entropy is a suitable loss function that recovers the ground truth concrete score.

**Proposition 3.2 (Consistency of Score Entropy)**: Suppose p is fully supported and w_{xy} > 0. As the number of samples and model capacity approaches ∞, the optimal θ* that minimizes Equation 5 satisfies s_{θ*}(x)_y = p(y)/p(x) for all pairs x, y. Furthermore, L_SE will be 0 at θ*.

**Theorem 3.4 (Denoising Score Entropy)**: Suppose p is a perturbation of a base density p_0 by a transition kernel p(·|·). The score entropy L_SE is equivalent (up to a constant independent of θ) to the denoising score entropy L_DSE:

```
E_{x_0∼p_0, x∼p(·|x_0)} [∑_{y≠x} w_{xy} (s_θ(x)_y − p(y|x_0)/p(x|x_0) log s_θ(x)_y)]
```

### 3.2. Likelihood Bound For Score Entropy Discrete Diffusion

The score entropy can be used to define an ELBO for likelihood-based training and evaluation.

**Theorem 3.6 (Likelihood Training and Evaluation)**: For the diffusion and forward probabilities defined above:

```
−log p_θ^0(x_0) ≤ L_DWDSE(x_0) + D_KL(p_{T|0}(·|x_0) || p_base)
```

where L_DWDSE(x_0) is the diffusion weighted denoising score entropy for data point x_0.

### 3.3. Practical Implementation

In practice, our state factorizes into sequences X = {1, ..., n}^d to form sequences x = x_1...x_d. We choose a sparse structured matrix that perturbs tokens independently with a matrix Q_t^tok. We build our score network s_θ(·, t) : {1, ..., n}^d → R^{d×n} as a seq-to-seq map.

## 4. Simulating Reverse Diffusion with Concrete Scores

Given our scores s_θ, we derive various strategies for simulating a path x_t = x_t^1 x_t^2...x_t^d ∼ p_t of the reverse diffusion process.

### 4.1. Time-Reversal Strategies

**Theorem 4.1 (Discrete Tweedie's Theorem)**: Suppose that p_t follows the diffusion ODE dp_t = Qp_t. Then the true denoiser is given by:

```
p_{0|t}(x_0|x_t) = exp(−tQ)[p_t(i)/p_t(x_t)]_{i=1}^N x_0 exp(tQ)(x_t, x_0)
```

**Theorem 4.2 (Tweedie τ-leaping)**: Let p_{t−Δt|t}^tweedie(x_{t−Δt}|x_t) be the probability of the token update rule. Assuming s_θ is learned perfectly, this minimizes the KL divergence with the true reverse p_{t−Δt|t}(x_{t−Δt}|x_t) for all τ-leaping strategies.

### 4.2. Arbitrary Prompting and Infilling

Our concrete score can be used to enable greater control over the generative process. We consider the infilling problem:

```
p_t(x_Ω̄|x_Ω = y)    Ω unfilled indices, Ω̄ filled
```

By Bayes' rule, the conditional scores can be recovered exactly from the unconditional score:

```
p_t(x_Ω̄ = z'|x_Ω = y) / p_t(x_Ω̄ = z|x_Ω = y) = p_t(x = z' ⊕_Ω y) / p_t(x = z ⊕_Ω y)
```

## 5. Experiments

We empirically validate our score entropy discrete diffusion (SEDD) model on a variety of language modeling tasks.

### 5.1. Model and Training Setup

Our core model is based on the diffusion transformer architecture, which incorporates time conditioning into a standard encoder-only transformer architecture. We construct SEDD Absorb and SEDD Uniform, which correspond to the matrices Q_uniform and Q_absorb respectively.

### 5.2. Language Modeling Comparison

#### 5.2.1. TEXT8 Dataset

| Type | Method | BPC (↓) |
|------|--------|---------|
| Autoregressive | Backbone IAF/SCF | 1.88 |
| | AR Argmax Flow | 1.39 |
| | Discrete Flow | 1.23 |
| | Autoregressive | 1.23 |
| Non-autoregressive | Mult. Diffusion | ≤1.72 |
| | MAC | ≤1.40 |
| | BFN | ≤1.41 |
| | D3PM Uniform | ≤1.61 |
| | D3PM Absorb | ≤1.45 |
| Ours (NAR) | SEDD Uniform | ≤1.47 |
| | SEDD Absorb | ≤1.39 |

#### 5.2.2. OneBillion Words Dataset

| Type | Method | Perplexity (↓) |
|------|--------|----------------|
| Autoregressive | Transformer | 31.98 |
| Diffusion | D3PM Absorb | ≤77.50 |
| | Diffusion-LM | ≤118.62 |
| | BERT-Mouth | ≤142.89 |
| | DiffusionBert | ≤63.78 |
| Ours (Diffusion) | SEDD Uniform | ≤40.25 |
| | SEDD Absorb | ≤32.79 |

#### 5.2.3. GPT-2 Zero Shot Tasks

| Size | Model | LAMBADA | WikiText2 | PTB | WikiText103 | 1BW |
|------|-------|---------|-----------|-----|-------------|-----|
| Small | GPT-2 | 45.04 | 42.43 | 138.43 | 41.60 | 75.20 |
| | SEDD Absorb | ≤50.92 | ≤41.84 | ≤114.24 | ≤40.62 | ≤79.29 |
| | SEDD Uniform | ≤65.40 | ≤50.27 | ≤140.12 | ≤49.60 | ≤101.37 |
| Medium | GPT-2 | 35.66 | 31.80 | 123.14 | 31.39 | 55.72 |
| | SEDD Absorb | ≤42.77 | ≤31.04 | ≤87.12 | ≤29.98 | ≤61.19 |

### 5.3. Language Generation Comparison

#### 5.3.1. Unconditional Generation

SEDD matches GPT-2 quality using 32× fewer network evaluations and outperforms by 6-8× when using the full 2048 steps. SEDD forms a predictable log-log linear pareto frontier between the number of sampling steps and generative perplexity.

#### 5.3.2. Infilling Conditional Generation

| Method | Annealing | Mauve (↑) |
|--------|-----------|-----------|
| GPT-2 | Nucleus-0.95 | 0.955 |
| | None | 0.802 |
| SSD-LM | Logit Threshold-0.95 | 0.919 |
| | None | 0.312 |
| SEDD Standard | None | 0.957 |
| SEDD Infill | None | 0.942 |

SEDD with standard prompting beats both GPT-2 and SSD-LM. SEDD also offers more flexibility (enabling infilling generation with comparable performance) and does not require distribution annealing techniques for good generation.

## 6. Related Work

**Continuous Diffusion Models for Text Data**: Initially proposed by Li et al. (2022), continuous language diffusion models embed tokens in a latent space, learn a diffusion model there, and take the nearest neighbor to dequantize.

**Discrete Diffusion Models**: Most discrete diffusion works follow the framework set out by D3PM (Austin et al., 2021) which mimics "mean prediction".

**SEDD vs Prior Work**: SEDD is a discrete diffusion model that focuses on score matching, the crucial ingredient for continuous diffusions. SEDD focuses on a principled, scalable, and performant objective (namely denoising score entropy), filling in shortcomings found in previous works.

## 7. Conclusion

We have introduced score entropy discrete diffusion (SEDD) models, a discrete diffusion model that is parameterized by the concrete score and can be trained efficiently with our novel score entropy loss. SEDD beats previous language diffusion models and rivals autoregressive models for both perplexity and quality. We hope that future work can build off our framework to define alternatives to the modern autoregressive language modeling paradigm.