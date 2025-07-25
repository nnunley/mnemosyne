# Stage 2 Real Data Training - Progress Tracking

## Overview

Stage 2 focuses on training SEDD models with real data instead of synthetic patterns. This document tracks all experiments, findings, and optimizations.

## Key Discoveries

### 1. Synthetic vs Real Data Problem
- **Issue**: Original Stage 2 used fake "Exercism" data with patterns like `if x % 3 == 0:`
- **Impact**: Loss stuck at 6.7-8.4 (way too high!)
- **Solution**: Switch to real datasets (WikiText, mC4, etc.)
- **Expected**: Loss should drop to 2.5-4.0 with real data

### 2. Tokenizer Selection Journey

| Tokenizer | Vocab Size | Languages | Memory | Recommendation |
|-----------|------------|-----------|---------|----------------|
| GPT-2 | 50,257 | English only | 0.8 GB | Good for English |
| XLM-RoBERTa | 250,002 | 100 langs | 3.8 GB | Good multilingual |
| mBART | 250,054 | 50 langs | 3.8 GB | Failed to load |
| mT5 | 250,112 | 101 langs | 3.8 GB | Failed to load |
| **ByT5** | **384** | **ALL** | **0.4 GB** | **BEST CHOICE** ✅ |

### 3. ByT5 Advantages
- **Byte-level**: Only 384 tokens (3 special + 256 bytes + 125 extra_id)
- **Universal**: Works with ANY language without vocabulary limits
- **Multimodal Ready**: Everything becomes bytes (text, images, audio)
- **Efficient**: Despite longer sequences, tiny vocabulary = less memory
- **Future-proof**: No need to retrain tokenizer for new languages

### 4. The mC4 Download Problem
- **Issue**: mC4 dataset has 11,264 files, downloading at ~8 seconds/file
- **Impact**: Would take 25+ hours to download!
- **Solution**: Use `streaming=True` in HuggingFace datasets
- **Result**: Start training immediately, download on-demand

## Experiments Timeline

### Experiment 1: Fix Stage 2 with Real Data
- **File**: `stage2-real-data-fixed.yaml`
- **Tokenizer**: GPT-2
- **Dataset**: WikiText-103
- **Status**: Created but not deployed (moved to multilingual)

### Experiment 2: Test Tokenizers
- **File**: `stage2-real-data-test.yaml`
- **Purpose**: Compare different tokenizers
- **Result**: ByT5 wins on all metrics

### Experiment 3: XLM-RoBERTa Multilingual
- **File**: `stage2-multilingual.yaml`
- **Tokenizer**: XLM-RoBERTa (250K vocab)
- **Languages**: 100
- **Status**: Created but moved to ByT5

### Experiment 4: Generic Multilingual
- **File**: `stage2-generic-multilingual.yaml`
- **Tokenizer**: ByT5 (default), with other options
- **Dataset**: mC4 (10 languages)
- **Problem**: Non-streaming, 25+ hour download!
- **Status**: Stopped after 1h 23m (only 2% done)

### Experiment 5: ByT5 with Streaming ✅
- **File**: `stage2-byt5-streaming.yaml`
- **Tokenizer**: ByT5
- **Dataset**: mC4 with streaming
- **Languages**: 5 (en, es, fr, de, zh)
- **Training**: 5000 steps, batch size 4, grad accum 8
- **Status**: Currently running!

## Technical Implementation Details

### Streaming Setup
```python
# OLD WAY (downloads everything first)
dataset = load_dataset("mc4", "en", split="train[:10000]")

# NEW WAY (streaming)
dataset = load_dataset("mc4", "en", split="train", streaming=True)
```

### Multilingual Interleaving
```python
datasets = []
for lang in ["en", "es", "fr", "de", "zh"]:
    ds = load_dataset("mc4", lang, split="train", streaming=True)
    datasets.append(ds)

# Balanced sampling from all languages
combined = interleave_datasets(datasets)
```

### ByT5 Tokenization
```python
tokenizer = AutoTokenizer.from_pretrained("google/byt5-small")
# Only 384 tokens!
# Everything is bytes: "Hello" → [72, 101, 108, 108, 111]
```

## Storage and Infrastructure

### /fast Directory
- **Mount**: `/dev/nvme0n1p3` (not nvme1n1 as expected)
- **Size**: 8.2TB total, 1.3TB free
- **Usage**: 72% (3.3TB used)
- **Cached**: 38GB of mC4 data already downloaded

### GPU Status
- **RTX 4070 Ti**: 12GB VRAM (GPU 0) - Currently used
- **RTX 3090**: 24GB VRAM (GPU 1) - Available for larger models

### MLflow Issues
- **Problem**: DNS resolution failing for mlflow.mlflow.svc.cluster.local
- **Impact**: No metrics logging (training continues)
- **Workaround**: Training saves checkpoints locally

## Current Status (July 25, 2025)

### Active Training
- **Job**: `stage2-byt5-streaming`
- **Pod**: `stage2-byt5-streaming-tqvc8`
- **Status**: Installing dependencies (cached, should be fast)
- **Next**: Will start streaming training on GPU

### Expected Outcomes
1. Loss should drop from 6.7-8.4 → 2.5-4.0
2. Perplexity should improve significantly
3. Multilingual generation capability
4. ~2 hours total training time for 5000 steps

## Next Steps

1. **Monitor Current Training**: Watch for loss improvements
2. **Validate Generation**: Test multilingual prompts
3. **Scale Up**: Add more languages if successful
4. **Custom Docker Image**: Pre-install dependencies
5. **Fix MLflow**: Resolve DNS issues for metrics

## Lessons Learned

1. **Always use real data** - Synthetic patterns don't work
2. **Streaming is critical** for large datasets
3. **ByT5 is the future** for multilingual/multimodal
4. **Cache everything** in /fast directory
5. **GPU detection** requires `runtimeClassName: nvidia`

## Commands Reference

```bash
# Check training progress
kubectl logs stage2-byt5-streaming-tqvc8 -n ray-cluster --tail=50

# Monitor GPU usage
kubectl exec stage2-byt5-streaming-tqvc8 -n ray-cluster -- nvidia-smi

# Check storage
kubectl exec stage2-byt5-streaming-tqvc8 -n ray-cluster -- df -h /fast

# Delete failed job
kubectl delete job stage2-generic-multilingual -n ray-cluster
```

## Files Created

1. `/k8s/stages/stage2-real-data-fixed.yaml`
2. `/k8s/stages/stage2-real-data-test.yaml`
3. `/k8s/stages/stage2-multilingual.yaml`
4. `/k8s/stages/stage2-generic-multilingual.yaml`
5. `/k8s/stages/stage2-byt5-streaming.yaml` ✅
6. `/docs/TOKENIZER_COMPARISON.md`
7. `/docs/MULTIMODAL_TOKENIZER_IMPLICATIONS.md`
8. `/docs/STAGE2_TRACKING.md` (this file)

---
*Last Updated: July 25, 2025, 01:44 UTC*
