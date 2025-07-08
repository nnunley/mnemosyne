# Mercury: Ultra-Fast Language Models Based on Diffusion (MathJax Version)

**Inception Labs**

## Key Mathematical Formulations

### Diffusion Process

The Mercury models are defined by a pair of forward and reverse processes:

1. **Forward Process**: Starting from clean data $x \in \mathcal{X}$, we define latent variables $z_t \in \mathcal{X}$ over time steps $t = 1, ..., T$ via a Markov process $q(z_t|z_{t-1})$.

2. **Reverse Process**: Generate data by sampling $z_T \sim p(z_T)$ and applying $p(z_{t-1}|z_t)$ iteratively.

### Training Objective

The model parameters $\theta$ are chosen to minimize a denoising loss:

$$L(x) = -E_t[\gamma(t) \cdot E_{z_t \sim q} \log p_\theta(x|z_t)]$$

where:
- $\gamma(t) \geq 0$ is a user-specified weighting function
- $p_\theta(x|z_t)$ is a distribution over clean data $x$ given noisy data $z_t$

### Sequence-Level Diffusion

For sequences $x = x_1...x_d$, we use sparse structured matrices where nonzero entries are:

$$Q_t(x_1...x_i...x_d, x_1...\hat{x}_i...x_d) = Q_t^{\text{tok}}(x_i, \hat{x}_i)$$

The score network maps sequences to ratios:

$$s_\theta(x_1...x_i...x_d, t)_{i,\hat{x}_i} \approx \frac{p_t(x_1...\hat{x}_i...x_d)}{p_t(x_1...x_i...x_d)}$$

### Transition Matrices

For token-level transitions, we use:

$$p_t^{\text{tok}}(\cdot|x) = \text{x-th column of } \exp(\sigma(t) \cdot Q^{\text{tok}})$$

where $\sigma(t) = \int_0^t \sigma(s)ds$ is the cumulative noise.

### Key Architectures

1. **Uniform Transition** ($Q_{\text{uniform}}$):
   $$Q_{\text{uniform}}[i,j] = \begin{cases}
   \frac{1}{N-1} & \text{if } i \neq j \\
   -1 & \text{if } i = j
   \end{cases}$$

2. **Absorbing State** ($Q_{\text{absorb}}$):
   $$Q_{\text{absorb}}[i,j] = \begin{cases}
   -1 & \text{if } i = j < N \\
   1 & \text{if } j = N \\
   0 & \text{otherwise}
   \end{cases}$$

### Performance Metrics

- **Throughput**: 1109 tokens/sec (Mini), 737 tokens/sec (Small) on H100
- **Context Length**: Up to 32,768 tokens (128k with extensions)
- **Model Sizes**: ~50M to ~1B parameters
