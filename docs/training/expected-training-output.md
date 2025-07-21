# Expected Multi-GPU Training Output

## Successful Startup
```
2025-01-18 10:15:23,456 - __main__ - INFO - [Rank 0] Using device: cuda:0
2025-01-18 10:15:23,456 - __main__ - INFO - [Rank 0] GPU: NVIDIA GeForce RTX 4070 Ti
2025-01-18 10:15:23,456 - __main__ - INFO - [Rank 0] GPU Memory: 12.0 GB
2025-01-18 10:15:23,457 - __main__ - INFO - [Rank 1] Using device: cuda:1
2025-01-18 10:15:23,457 - __main__ - INFO - [Rank 1] GPU: NVIDIA GeForce RTX 3090
2025-01-18 10:15:23,457 - __main__ - INFO - [Rank 1] GPU Memory: 24.0 GB
2025-01-18 10:15:24,123 - __main__ - INFO - [Rank 0] Creating SmolLM3-SEDD model...
2025-01-18 10:15:24,123 - __main__ - INFO - [Rank 1] Creating SmolLM3-SEDD model...
2025-01-18 10:15:25,456 - __main__ - INFO - [Rank 0] Total parameters: 134,507,520
2025-01-18 10:15:25,456 - __main__ - INFO - [Rank 0] Trainable parameters: 134,507,520
2025-01-18 10:15:25,789 - __main__ - INFO - [Rank 0] Loading dataset...
2025-01-18 10:15:25,789 - __main__ - INFO - [Rank 1] Loading dataset...
2025-01-18 10:15:26,123 - __main__ - INFO - [Rank 0] Loaded dataset index: 135000 samples
2025-01-18 10:15:26,123 - __main__ - INFO - [Rank 1] Loaded dataset index: 135000 samples
2025-01-18 10:15:26,456 - __main__ - INFO - [Rank 0] Using 20 data files
2025-01-18 10:15:26,456 - __main__ - INFO - [Rank 1] Using 20 data files
2025-01-18 10:15:27,789 - __main__ - INFO - [Rank 0] Starting training...
2025-01-18 10:15:27,789 - __main__ - INFO - [Rank 1] Starting training...
```

## Training Progress
```
2025-01-18 10:16:45,123 - __main__ - INFO - Step 50, Loss: 8.4532, CE Loss: 8.4423, Entropy Loss: 0.0109, Perplexity: 4685.23, LR: 1.25e-05
2025-01-18 10:17:52,456 - __main__ - INFO - Step 100, Loss: 7.8921, CE Loss: 7.8814, Entropy Loss: 0.0107, Perplexity: 2678.45, LR: 2.50e-05
2025-01-18 10:19:01,789 - __main__ - INFO - Step 150, Loss: 7.3245, CE Loss: 7.3142, Entropy Loss: 0.0103, Perplexity: 1511.23, LR: 3.75e-05
2025-01-18 10:20:10,123 - __main__ - INFO - Step 200, Loss: 6.8932, CE Loss: 6.8834, Entropy Loss: 0.0098, Perplexity: 982.67, LR: 5.00e-05
```

## GPU Utilization (nvidia-smi)
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 535.183.01   Driver Version: 535.183.01   CUDA Version: 12.2     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  NVIDIA GeForce RTX 4070 Ti  On | 00000000:01:00.0 Off |                  Off |
| 45%   68C    P2   189W / 285W |  10234MiB / 12282MiB |     92%      Default |
+-------------------------------+----------------------+----------------------+
|   1  NVIDIA GeForce RTX 3090     On | 00000000:02:00.0 Off |                  N/A |
| 56%   72C    P2   312W / 350W |  14562MiB / 24576MiB |     89%      Default |
+-------------------------------+----------------------+----------------------+
```

## Checkpoint Saving
```
2025-01-18 10:35:45,123 - __main__ - INFO - Saved checkpoint at step 1000
2025-01-18 10:35:45,456 - __main__ - INFO - Checkpoint saved to /fast/models/smollm3-stage1/checkpoint-1000
```

## MLflow Metrics
- **train_loss**: Decreasing from ~10.0 to ~5.0 over 10K steps
- **perplexity**: Decreasing from ~20K to ~150
- **learning_rate**: Following cosine schedule from 0 to 1e-3 back to 0
- **gpu_memory_used**: 
  - GPU 0 (RTX 4070 Ti): ~10-11 GB
  - GPU 1 (RTX 3090): ~14-15 GB
- **ce_loss**: Main loss component, tracks train_loss closely
- **entropy_loss**: Small regularization term ~0.01

## Training Speed
- **Tokens/second**: ~8,000-10,000 (combined across both GPUs)
- **Steps/minute**: ~12-15 (with gradient accumulation)
- **Time to 10K steps**: ~11-14 hours

## Final Output
```
2025-01-18 21:45:23,456 - __main__ - INFO - [Rank 0] Reached max steps (10000)
2025-01-18 21:45:24,789 - __main__ - INFO - Training complete!
2025-01-18 21:45:24,789 - __main__ - INFO - Final model saved to /fast/models/smollm3-stage1/final
2025-01-18 21:45:25,123 - __main__ - INFO - final_step: 10000
2025-01-18 21:45:25,123 - __main__ - INFO - total_parameters: 134507520
```

## Common Issues and Solutions

### Issue: Only one GPU being used
**Symptom**: Only see logs from `[Rank 0]`
**Solution**: Check that Ray cluster has 2 GPU workers and both are running

### Issue: Out of Memory
**Symptom**: `CUDA out of memory` errors
**Solution**: Reduce batch_size in the config (currently 8) or increase gradient_accumulation_steps

### Issue: Slow training
**Symptom**: < 5000 tokens/second
**Solution**: Check GPU utilization, ensure both GPUs are >80% utilized

### Issue: High perplexity
**Symptom**: Perplexity > 1000 after 5K steps
**Solution**: Check dataset quality, may need to adjust learning rate or model size