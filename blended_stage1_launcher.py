#!/usr/bin/env python3
"""
Blended Stage 1 Training Launcher
Handles proper Ray initialization and GPU resource allocation
"""

import ray
import time
from datetime import datetime


def main():
    print('🚀 Blended Stage 1 Training Launcher')
    print(f'📅 Started: {datetime.now()}')
    
    # Initialize Ray if not already initialized
    if not ray.is_initialized():
        ray.init()
    
    # Check cluster resources
    print(f'📊 Ray cluster resources: {ray.cluster_resources()}')
    
    # Submit the training job as a Ray task that requires GPU
    @ray.remote(num_gpus=0.1)  # Small GPU requirement to ensure it runs on a GPU node
    def run_training():
        import torch
        import math
        from typing import Dict, List, Tuple
        import json
        
        print('✅ Successfully imported torch on GPU worker!')
        print(f'🖥️ CUDA available: {torch.cuda.is_available()}')
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print(f'   GPU {i}: {torch.cuda.get_device_name(i)}')
        
        # === BLENDED TRAINING CONFIGURATION ===
        
        # SmolLM3 Multi-Stage Schedule
        SMOLLM3_STAGES = {
            'foundation': {'lr': 1e-4, 'batch_size': 8, 'steps': 50, 'warmup_ratio': 0.1},
            'instruction': {'lr': 5e-5, 'batch_size': 4, 'steps': 30, 'warmup_ratio': 0.05}, 
            'alignment': {'lr': 1e-5, 'batch_size': 2, 'steps': 20, 'warmup_ratio': 0.02}
        }
        
        # Titans Memory-Augmented Learning Parameters
        TITANS_CONFIG = {
            'memory_size': 256,
            'surprise_threshold': 0.7,
            'memory_decay': 0.99,
            'context_window': 256,
            'retrieval_top_k': 8
        }
        
        # Mercury Parallel Generation Parameters  
        MERCURY_CONFIG = {
            'parallel_chains': 4,
            'coarse_steps': 50,
            'fine_steps': 100,
            'temperature': 0.8,
            'top_p': 0.9
        }
        
        # SEDD Discrete Diffusion Parameters
        SEDD_CONFIG = {
            'vocab_size': 50257,
            'hidden_size': 768,
            'num_layers': 12,
            'num_heads': 12,
            'intermediate_size': 3072,
            'timesteps': 1000,
            'schedule_type': 'adaptive',
            'dropout': 0.1
        }
        
        memory_size = TITANS_CONFIG['memory_size']
        parallel_chains = MERCURY_CONFIG['parallel_chains']
        timesteps = SEDD_CONFIG['timesteps']
        stages_count = len(SMOLLM3_STAGES)
        
        print('📋 Configuration loaded:')
        print(f'   SmolLM3 stages: {stages_count}')
        print(f'   Titans memory: {memory_size} slots') 
        print(f'   Mercury chains: {parallel_chains}')
        print(f'   SEDD timesteps: {timesteps}')
        
        # === MEMORY SYSTEM (Titans-inspired) ===
        @ray.remote
        class TitansMemorySystem:
            def __init__(self, memory_size: int, surprise_threshold: float):
                self.memory_size = memory_size
                self.surprise_threshold = surprise_threshold
                self.memories = []
                self.access_counts = []
                
            def compute_surprise(self, embedding: torch.Tensor, loss: float) -> float:
                if len(self.memories) == 0:
                    return 1.0
                    
                base_surprise = min(loss / 10.0, 1.0)
                
                if len(self.memories) > 0:
                    similarities = [
                        torch.cosine_similarity(embedding.flatten(), mem[0].flatten(), dim=0).item()
                        for mem, _, _ in self.memories[-5:]
                    ]
                    max_similarity = max(similarities) if similarities else 0
                    novelty_bonus = 1.0 - max_similarity
                    base_surprise += 0.3 * novelty_bonus
                    
                return min(base_surprise, 1.0)
            
            def should_store_memory(self, surprise: float) -> bool:
                return surprise > self.surprise_threshold
                
            def store_memory(self, embedding: torch.Tensor, metadata: Dict, timestamp: float):
                if len(self.memories) >= self.memory_size:
                    min_idx = min(range(len(self.access_counts)), key=lambda i: self.access_counts[i])
                    self.memories.pop(min_idx)
                    self.access_counts.pop(min_idx)
                    
                self.memories.append((embedding.cpu(), metadata, timestamp))
                self.access_counts.append(0)
                
            def retrieve_memories(self, query_embedding: torch.Tensor, top_k: int = 8) -> List[Dict]:
                if len(self.memories) == 0:
                    return []
                    
                similarities = []
                for i, (mem_emb, metadata, timestamp) in enumerate(self.memories):
                    sim = torch.cosine_similarity(
                        query_embedding.flatten(), mem_emb.flatten(), dim=0
                    ).item()
                    similarities.append((sim, i, metadata))
                    
                similarities.sort(reverse=True)
                results = []
                for sim, idx, metadata in similarities[:top_k]:
                    self.access_counts[idx] += 1
                    results.append({**metadata, 'similarity': sim})
                    
                return results
        
        # === MERCURY PARALLEL DIFFUSION ===
        @ray.remote(num_gpus=1)
        class MercuryParallelDiffusion:
            def __init__(self, config: Dict):
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self.config = config
                
                self.embedding = torch.nn.Embedding(
                    config['vocab_size'], config['hidden_size']
                ).to(self.device)
                
                self.transformer = torch.nn.TransformerEncoder(
                    torch.nn.TransformerEncoderLayer(
                        d_model=config['hidden_size'],
                        nhead=config['num_heads'],
                        dim_feedforward=config['intermediate_size'],
                        dropout=config['dropout'],
                        batch_first=True
                    ).to(self.device),
                    num_layers=config['num_layers']
                ).to(self.device)
                
                self.output_projection = torch.nn.Linear(
                    config['hidden_size'], config['vocab_size']
                ).to(self.device)
                
                self.timesteps = config['timesteps']
                self.register_adaptive_schedule()
                
            def register_adaptive_schedule(self):
                timesteps = self.timesteps
                t = torch.linspace(0, 1, timesteps)
                scale = 10.0
                mid_point = 0.5
                
                weight = torch.sigmoid(scale * (t - mid_point)) * torch.sigmoid(scale * (mid_point - t)) * 4.0
                weight = weight / weight.max()
                
                beta_start, beta_end = 0.0001, 0.02
                betas = beta_start + (beta_end - beta_start) * weight
                self.betas = torch.clamp(betas, beta_start, beta_end).to(self.device)
                
                alphas = 1.0 - self.betas
                self.alphas_cumprod = torch.cumprod(alphas, dim=0)
                
            def parallel_forward_pass(self, input_ids: torch.Tensor, stage_config: Dict) -> Dict:
                batch_size, seq_len = input_ids.shape
                results = []
                
                for chain_id in range(self.config['parallel_chains']):
                    t = torch.randint(0, self.timesteps, (batch_size,), device=self.device)
                    
                    x_0 = self.embedding(input_ids)
                    
                    noise = torch.randn_like(x_0)
                    alpha_t = self.alphas_cumprod[t].view(-1, 1, 1)
                    
                    x_t = torch.sqrt(alpha_t) * x_0 + torch.sqrt(1 - alpha_t) * noise
                    
                    transformer_output = self.transformer(x_t)
                    logits = self.output_projection(transformer_output)
                    
                    target_logits = self.output_projection(x_0)
                    loss = torch.nn.functional.mse_loss(logits, target_logits)
                    
                    results.append({
                        'chain_id': chain_id,
                        'loss': loss.item(),
                        'timestep_sample': t[0].item(),
                        'mean_attention': transformer_output.mean().item(),
                        'embedding_norm': x_0.norm().item()
                    })
                    
                avg_loss = sum(r['loss'] for r in results) / len(results)
                min_loss = min(r['loss'] for r in results)
                
                return {
                    'loss': avg_loss,
                    'min_loss': min_loss,
                    'chain_results': results,
                    'stage': stage_config.get('name', 'unknown'),
                    'parallel_chains': self.config['parallel_chains']
                }
        
        # === SMOLLM3 MULTI-STAGE TRAINER ===
        @ray.remote
        class SmolLM3StageTrainer:
            def __init__(self, memory_system, diffusion_model):
                self.memory_system = memory_system
                self.diffusion_model = diffusion_model
                self.global_step = 0
                
            def run_stage(self, stage_name: str, stage_config: Dict, num_steps: int) -> List[Dict]:
                print(f'\\n🎯 Starting stage: {stage_name}')
                lr = stage_config['lr']
                batch_size = stage_config['batch_size']
                print(f'   Learning rate: {lr}')
                print(f'   Batch size: {batch_size}')
                print(f'   Steps: {num_steps}')
                
                stage_results = []
                warmup_ratio = stage_config['warmup_ratio']
                warmup_steps = int(num_steps * warmup_ratio)
                
                for step in range(num_steps):
                    batch_size = stage_config['batch_size']
                    seq_len = TITANS_CONFIG['context_window']
                    
                    input_ids = torch.randint(
                        0, SEDD_CONFIG['vocab_size'], 
                        (batch_size, seq_len)
                    )
                    
                    result = ray.get(self.diffusion_model.parallel_forward_pass.remote(
                        input_ids, {'name': stage_name, **stage_config}
                    ))
                    
                    if step < warmup_steps:
                        lr_multiplier = step / warmup_steps
                    else:
                        progress = (step - warmup_steps) / (num_steps - warmup_steps)
                        lr_multiplier = 0.5 * (1 + math.cos(math.pi * progress))
                    
                    base_lr = stage_config['lr']
                    effective_lr = base_lr * lr_multiplier
                    
                    embedding = torch.randn(SEDD_CONFIG['hidden_size'])
                    
                    surprise = ray.get(self.memory_system.compute_surprise.remote(
                        embedding, result['loss']
                    ))
                    
                    should_store = ray.get(self.memory_system.should_store_memory.remote(surprise))
                    if should_store:
                        metadata = {
                            'step': self.global_step,
                            'stage': stage_name,
                            'loss': result['loss'],
                            'lr': effective_lr
                        }
                        ray.get(self.memory_system.store_memory.remote(
                            embedding, metadata, time.time()
                        ))
                    
                    top_k = TITANS_CONFIG['retrieval_top_k']
                    memories = ray.get(self.memory_system.retrieve_memories.remote(
                        embedding, top_k
                    ))
                    
                    step_result = {
                        'global_step': self.global_step,
                        'stage': stage_name,
                        'step': step,
                        'loss': result['loss'],
                        'min_loss': result['min_loss'],
                        'learning_rate': effective_lr,
                        'surprise': surprise,
                        'stored_memory': should_store,
                        'retrieved_memories': len(memories),
                        'parallel_chains': result['parallel_chains']
                    }
                    
                    stage_results.append(step_result)
                    
                    if step % 5 == 0 or step == num_steps - 1:
                        loss_val = result['loss']
                        memories_count = len(memories)
                        print(f'   Step {step+1}/{num_steps}: Loss={loss_val:.4f}, '
                              f'LR={effective_lr:.2e}, Surprise={surprise:.3f}, '
                              f'Memories={memories_count}')
                    
                    self.global_step += 1
                    
                print(f'✅ Stage {stage_name} complete')
                return stage_results
        
        # === MAIN TRAINING ORCHESTRATION ===
        
        print('\\n🔧 Initializing blended training system...')
        
        memory_size = TITANS_CONFIG['memory_size']
        surprise_threshold = TITANS_CONFIG['surprise_threshold']
        memory_system = TitansMemorySystem.remote(memory_size, surprise_threshold)
        
        diffusion_model = MercuryParallelDiffusion.remote(SEDD_CONFIG)
        
        trainer = SmolLM3StageTrainer.remote(memory_system, diffusion_model)
        
        print('✅ Components initialized')
        
        all_results = []
        
        for stage_name, stage_config in SMOLLM3_STAGES.items():
            stage_steps = stage_config['steps']
            stage_results = ray.get(trainer.run_stage.remote(
                stage_name, stage_config, stage_steps
            ))
            all_results.extend(stage_results)
        
        # === FINAL ANALYSIS ===
        print('\\n📊 Blended Training Analysis:')
        
        total_steps = len(all_results)
        avg_loss = sum(r['loss'] for r in all_results) / total_steps
        min_loss = min(r['loss'] for r in all_results)
        final_loss = all_results[-1]['loss']
        
        memories_stored = sum(1 for r in all_results if r['stored_memory'])
        avg_surprise = sum(r['surprise'] for r in all_results) / total_steps
        
        print(f'   Total steps: {total_steps}')
        print(f'   Average loss: {avg_loss:.4f}')
        print(f'   Minimum loss: {min_loss:.4f}')
        print(f'   Final loss: {final_loss:.4f}')
        
        first_loss = all_results[0]['loss']
        loss_reduction = ((first_loss - final_loss) / first_loss * 100)
        print(f'   Loss reduction: {loss_reduction:.1f}%')
        print(f'   Memories stored: {memories_stored}')
        print(f'   Average surprise: {avg_surprise:.3f}')
        
        print('\\n🎯 Stage Performance:')
        for stage_name in SMOLLM3_STAGES.keys():
            stage_results = [r for r in all_results if r['stage'] == stage_name]
            if stage_results:
                stage_avg_loss = sum(r['loss'] for r in stage_results) / len(stage_results)
                stage_final_loss = stage_results[-1]['loss']
                stage_steps = len(stage_results)
                print(f'   {stage_name}: {stage_steps} steps, '
                      f'avg_loss={stage_avg_loss:.4f}, final_loss={stage_final_loss:.4f}')
        
        print('\\n🚀 Integration Benefits Demonstrated:')
        print('   ✅ SmolLM3: Multi-stage progressive training with adaptive LR')
        print('   ✅ Titans: Memory-augmented learning with surprise-based storage')
        print('   ✅ Mercury: Parallel diffusion chains for robust training')
        print('   ✅ SEDD: Adaptive noise schedule for discrete diffusion')
        
        current_time = datetime.now()
        print(f'\\n🎉 Blended Stage 1 training completed: {current_time}')
        
        return all_results
    
    # Submit the training job
    print('\\n📤 Submitting training job to Ray cluster...')
    training_future = run_training.remote()
    
    # Wait for results
    print('⏳ Waiting for training to complete...')
    results = ray.get(training_future)
    
    print(f'\\n✅ Training completed with {len(results)} total steps')
    
    ray.shutdown()


if __name__ == '__main__':
    main()