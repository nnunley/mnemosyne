# Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution (MathJax Version)

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


**Authors**: Aaron Lou, Chenlin Meng, Stefano Ermon

## Key Mathematical Formulations

### Discrete Diffusion Process

We model probability distributions over finite support $\mathcal{X} = \{1, ..., N\}$. The diffusion process evolves distributions $p_t \in \mathbb{R}^N$ according to:

$$\frac{dp_t}{dt} = Q_t p_t, \quad p_0 \approx p_{\text{data}}$$

where $Q_t$ are diffusion matrices with:
- Non-negative off-diagonal entries
- Columns sum to zero

### Transition Densities

The transition densities from the columns of $Q_t$ are:

$$p(x_{t+\Delta t} = y | x_t = x) = \delta_{xy} + Q_t(y, x)\Delta t + O(\Delta t^2)$$

### Reverse Process

The reverse process uses diffusion matrix $\bar{Q}_t$:

$$\frac{dp_{T-t}}{dt} = \bar{Q}_{T-t} p_{T-t}$$

where:
$$\bar{Q}_t(y, x) = \frac{p_t(y)}{p_t(x)} Q_t(x, y)$$
$$\bar{Q}_t(x, x) = -\sum_{y \neq x} \bar{Q}_t(y, x)$$

The ratios $\frac{p_t(y)}{p_t(x)}$ are called the **concrete score**.

### Score Entropy Loss

**Definition**: The score entropy $L_{SE}$ for distribution $p$, weights $w_{xy} \geq 0$, and score network $s_\theta(x)_y$ is:

$$L_{SE} = E_{x \sim p}\left[\sum_{y \neq x} w_{xy}\left(s_\theta(x)_y - \frac{p(y)}{p(x)}\log s_\theta(x)_y + K\left(\frac{p(y)}{p(x)}\right)\right)\right]$$

where $K(a) = a(\log a - 1)$ ensures $L_{SE} \geq 0$.

### Denoising Score Entropy

For practical training, we use the denoising variant:

$$L_{DSE} = E_{x_0 \sim p_0, x \sim p(\cdot|x_0)}\left[\sum_{y \neq x} w_{xy}\left(s_\theta(x)_y - \frac{p(y|x_0)}{p(x|x_0)}\log s_\theta(x)_y\right)\right]$$

### Likelihood Bound

Using Dynkin's formula, the log likelihood is bounded by:

$$-\log p_\theta^0(x_0) \leq L_{DWDSE}(x_0) + D_{KL}(p_{T|0}(\cdot|x_0) \| p_{\text{base}})$$

where $L_{DWDSE}$ is the diffusion-weighted denoising score entropy:

$$L_{DWDSE}(x_0) = \int_0^T E_{x_t \sim p_{t|0}(\cdot|x_0)}\left[\sum_{y \neq x_t} Q_t(x_t, y)\left(s_\theta(x_t, t)_y - \frac{p_{t|0}(y|x_0)}{p_{t|0}(x_t|x_0)}\log s_\theta(x_t, t)_y + K\left(\frac{p_{t|0}(y|x_0)}{p_{t|0}(x_t|x_0)}\right)\right)\right]dt$$

### Discrete Tweedie's Theorem

The optimal denoiser is given by:

$$p_{0|t}(x_0|x_t) = \frac{\exp(-tQ)\left[\frac{p_t(i)}{p_t(x_t)}\right]_{i=1}^N x_0}{\exp(tQ)(x_t, x_0)}$$

### Tweedie τ-Leaping

For practical sampling, token transition probabilities are:

$$P(x_i^{t-\Delta t} | x_t) = \left[\exp(-\sigma_{\Delta t}^t Q) s_\theta(x_t, t)\right]_i \cdot \exp(\sigma_{\Delta t}^t Q)(x_i^t, x_i^{t-\Delta t})$$

where $\sigma_{\Delta t}^t = \sigma(t) - \sigma(t-\Delta t)$.

### Arbitrary Infilling

For conditional generation with filled positions $\Omega$ and unfilled $\bar{\Omega}$:

$$\frac{p_t(x_{\bar{\Omega}} = z' | x_\Omega = y)}{p_t(x_{\bar{\Omega}} = z | x_\Omega = y)} = \frac{p_t(x = z' \oplus_\Omega y)}{p_t(x = z \oplus_\Omega y)}$$

This allows infilling from any position using the unconditional score.

### Key Results

1. **Perplexity**: 25-75% reduction vs existing diffusion models
2. **Generation**: 6-8× better than unannealed GPT-2
3. **Efficiency**: Similar quality with 32× fewer evaluations
4. **Flexibility**: Arbitrary position infilling without special training