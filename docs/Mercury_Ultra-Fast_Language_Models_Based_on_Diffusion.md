# Mercury: Ultra-Fast Language Models Based on Diffusion

**Inception Labs**

Samar Khanna*, Siddhant Kharbanda*, Shufan Li*, Harshit Varma*, Eric Wang*  
Sawyer Birnbaum∧, Ziyang Luo∧, Yanis Miraoui∧, Akash Palrecha∧  
Stefano Ermon♯, Aditya Grover♯, Volodymyr Kuleshov♯  

*∧♯equal core, cross-function, senior contributors listed alphabetically.  
hello@inceptionlabs.ai

## Abstract

We present Mercury, a new generation of commercial-scale large language models (LLMs) based on diffusion. These models are parameterized via the Transformer architecture and trained to predict multiple tokens in parallel. In this report, we detail Mercury Coder, our first set of diffusion LLMs designed for coding applications. Currently, Mercury Coder comes in two sizes: Mini and Small. These models set a new state-of-the-art on the speed-quality frontier. Based on independent evaluations conducted by Artificial Analysis, Mercury Coder Mini and Mercury Coder Small achieve state-of-the-art throughputs of 1109 tokens/sec and 737 tokens/sec, respectively, on NVIDIA H100 GPUs and outperform speed-optimized frontier models by up to 10× on average while maintaining comparable quality. We discuss additional results on a variety of code benchmarks spanning multiple languages and use-cases as well as real-world validation by developers on Copilot Arena, where the model currently ranks second on quality and is the fastest model overall. We also release a public API at platform.inceptionlabs.ai and free playground at chat.inceptionlabs.ai.

## Contents

1. Introduction
   1.1 Contributions
2. Inception Mercury Model Family
   2.1 Training
   2.2 Inference
3. Capabilities
   3.1 Baselines
   3.2 Coding Capabilities
      3.2.1 Evaluation Benchmarks
      3.2.2 Results
4. Acknowledgements

## 1. Introduction

Diffusion models have emerged as the state-of-the-art approach for generating images and videos, consistently producing high-quality, coherent, and diverse content. However, the application of diffusion to discrete data—particularly language—has remained limited to small-scale experiments. The advantage of diffusion relative to classical autoregressive models lies in its ability to perform parallel generation, which can greatly improve speed, in addition to fine-grained control, reasoning, and multi-modal data processing capabilities. Scaling diffusion models to the size of modern large language models (LLMs) while maintaining high performance has remained an open challenge.

In this report, we introduce Mercury—the first family of large-scale diffusion-based language models by Inception Labs. Mercury models achieve state-of-the-art performance and efficiency relative to comparable autoregressive (AR) models. Specifically, we present Mercury Coder, a set of Mercury models optimized for code. A predominant use-case of generative AI is for coding applications. Over 84% of developers have experience with code LLMs, highlighting the growing role of generative AI in streamlining software development. However, high per-user latency of prominent use-cases, such as auto-completion, code editing, and agentic workloads, limits wider adoption of coding applications. Accordingly, we focus our first set of Mercury models on coding.

Mercury Coder models demonstrate strong performance on key coding benchmarks, highlighting improved accuracy, correctness, and in-filling capabilities across commonly used programming languages. By generating tokens in parallel in a coarse-to-fine manner, our models make significantly better use of modern GPU architectures, which leads to a higher arithmetic intensity of the generation algorithm and overall improved computational efficiency. This drastically improves user experience, especially for latency-sensitive, decode-heavy applications such as coding assistants, agentic workloads, chain-of-thought reasoning, and edge computing. As AI inference demand continues to scale, diffusion models can reduce inference costs significantly, making them a more sustainable solution for large-scale AI deployment.

### 1.1 Contributions

• This paper describes the Mercury family of diffusion large language models (dLLMs), a new generation of LLMs that push the frontier of fast, high-quality text generation.
• Mercury is up to 10x faster than frontier speed-optimized LLMs. Our models run at over 1000 tokens/sec on NVIDIA H100s, a speed previously possible only using custom chips.
• In addition to ultra-fast speeds, our coding models are comparable in quality to high-speed commercial offerings on coding benchmarks covering diverse usecases, programming languages, and hardware backends.

## 2. Inception Mercury Model Family

This report introduces the Inception Mercury models, a line of speed-optimized dLLMs. Our first focus is on coding models. Coding is a highly latency sensitive domain and the ability to generate fast code directly influences user experience, agentic workloads, and complex reasoning. We present two models in the Mercury Coder series.

1. **Mercury Coder Mini**: Our Mini model features the highest speed as well as competitive quality. For the first time, we attain throughputs of 1100+ tokens/second on H100 GPUs in latency-optimized regimes, while maintaining quality comparable to that of popular speed-optimized, open-weights models.

2. **Mercury Coder Small**: Our Small model achieves benchmark performance that matches popular speed-optimized frontier models, while having 3-10x better throughput in latency-optimized regimes. They achieve speeds of 700+ tokens/second across coding workloads.

### 2.1 Training

The Mercury diffusion models are defined by a generation process that iteratively refines outputs in parallel starting from random noise and gradually transforming it into a sample from the data distribution. Our methods extend previous work through careful modifications to the data and computation to scale up learning. The overall model is trained on the order of trillions of tokens. The training data comprises a combination of web crawls along with carefully curated real and synthetic datasets derived from proprietary data sources. We conduct all our development on a large-scale cluster of NVIDIA H100s.

More formally, we define our diffusion models via a pair of forward and reverse processes. The forward or noising process q starts from clean data x∈X (a sequence of natural language tokens, e.g., a sequence of words) and defines a set of latent variables z_t∈X over time steps t = 1,...,T via a Markov process denoted as q(z_t|z_{t−1}). The latents z_t represent increasingly noisy versions of x, and the final z_T are designed to be distributed according to a known prior noise distribution p(z_T). The reverse or denoising process p generates data by first sampling z_T∼p(z_T) and then applying a model p(z_{t−1}|z_t) to iteratively denoise the data. This procedure defines a probability distribution p(x).

The model p is defined by learned parameters θ, hence we denote it by p_θ. The parameters are chosen to minimize a loss that fits p to reverse q. In practice, this can be achieved by first learning a denoising model, i.e., by minimizing:

L(x) = −E_t[γ(t)·E_{z_t∼q} log p_θ(x|z_t)],

where γ(t)≥0 is a user-specified function that assigns a weight to each noise level and p_θ(x|z_t) is a distribution over clean data x given noisy data z_t.

**Architecture**: Inception Mercury models are based on a Transformer architecture. Note that this choice of architecture is orthogonal to the fact that the Mercury models are diffusion-based. Diffusion implies specific training and generation algorithms, but does not pose constraints on the architecture of neural network that is trained.

**Fine-tuning and Alignment**: Inception Mercury Models can benefit from further pre-training, fine-tuning and alignment on downstream datasets via RLHF or DPO techniques to improve downstream performance. The key change for all stages is to replace the autoregressive loss with a denoising diffusion loss.

**Context Length**: Inception Mercury models support a context length of up to 32,768 tokens out of the box and up to 128k tokens with context extension approaches.

### 2.2 Inference

**Prompting**: In addition to generating full sequences from scratch, our inference methods support flexible generation conditioned on a prompt or context. The Mercury models support prompting as in traditional LLMs. This includes zero-shot prompting, few-shot prompting, and chain-of-thought.

**Serving**: To ensure maximum speed, we rely on a proprietary inference engine that implements highly efficient diffusion sampling. The engine features a dynamically batched sampling and paging implementation that can automatically navigate the speed/quality trade-off under production workloads. From a user's perspective, we can expose to the user an API compatible with the OpenAI standard. This backwards compatibility with existing APIs enables Mercury to serve as a drop-in replacement for autoregressive models.

## 3. Capabilities

This section provides an in-depth analysis on the capabilities of Mercury with regards to quality and decoding efficiency. Our model was tested on an API endpoint hosted in February 2025.

### 3.1 Baselines

We benchmark Mercury against four sets of autoregressive LLM baselines:

- **Open-Weights Speed-Optimized Models**: Llama 3.1, Qwen 2.5, Mistral, and DeepSeek V2 families.
- **Open-Weights Frontier Models**: DeepSeek V3
- **Closed-Weights Speed-Optimized Models**: Claude 3.5, GPT 4o, Gemini 2.0 Flash, Amazon Nova, and Codestral families.
- **Closed-Weights Frontier Models**: GPT 4o, Claude 3.5 Sonnet

### 3.2 Coding Capabilities

#### 3.2.1 Evaluation Benchmarks

- **HumanEval** and **MBPP**: Assess Python code generation based on test pass rates
- **EvalPlus**: Extends the evaluation to more test cases
- **LiveCodeBench**: Focuses on more sophisticated coding scenarios
- **MultiPL-E**: Evaluates multi-language code generation across C++, JavaScript, Java, PHP, Bash, and TypeScript
- **FIM**: Measures code in-filling ability targeting autocomplete-like scenarios

#### 3.2.2 Results

**Overall Coding Performance**: Mercury Coder Mini outperforms all open-weight models while being more than 8× faster and achieving speeds of around 1,100 tokens per second. Mercury Coder Small performs on par with frontier speed-optimized models like Claude 3.5 Haiku and Gemini 2.0 Flash, and is also much faster.

**Performance Comparison Table**:

| Model | HumanEval | MBPP | EvalPlus | MultiPL-E | LCB | BCB | Speed (tokens/s) |
|-------|-----------|------|----------|-----------|-----|-----|------------------|
| Mercury Coder Mini | 88.0 | 77.1 | 78.6 | 74.1 | 17.0 | 42.0 | 1109 |
| Mercury Coder Small | 90.0 | 76.6 | 80.4 | 76.2 | 25.0 | 45.5 | 737 |

**Fill-in-the-Middle**: Mercury Coder Mini and Mercury Coder Small achieve state-of-the-art performance in FIM tasks, surpassing all evaluated models, including Codestral 2501.

**Human Evaluation on Copilot Arena**: Mercury Coder Mini is tied for second place, surpassing the performance of speed-optimized models like GPT-4o Mini and Gemini-1.5-Flash and even larger models like GPT-4o. At the same time, it is the fastest model, with an average latency of just 25 ms, about 4 times faster than GPT-4o Mini.

**Scaling**: We observe that the performance of our larger Small model is consistently better than that of Mini across all benchmarks. These results highlight the potential of further scaling dLLMs.

## 4. Acknowledgements

We are grateful to the teams at Artificial Analysis and Copilot Arena for their support in independent third-party evaluation of our models.