#!/usr/bin/env python3
"""
HRM-Enhanced SmolLM-SEDD Model
Implementing Hierarchical Reasoning Model (H/L modules) with our neurosymbolic architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer

@dataclass
class HRMConfig:
    """Configuration for Hierarchical Reasoning Model"""
    # H-module (High-level, slow, abstract planning)
    h_hidden_size: int = 512
    h_num_layers: int = 3
    h_max_steps: int = 8
    h_convergence_threshold: float = 0.01
    
    # L-module (Low-level, fast, detailed computation)
    l_hidden_size: int = 384
    l_num_layers: int = 2
    l_max_steps: int = 16
    l_convergence_threshold: float = 0.005
    
    # Hierarchical convergence
    hierarchical_sync_interval: int = 4
    convergence_patience: int = 3
    adaptive_step_size: bool = True

class HierarchicalModule(nn.Module):
    """Base class for H and L modules"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Recurrent layers for iterative refinement
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=max(1, hidden_size // 64),
                dim_feedforward=hidden_size * 2,
                dropout=0.1,
                batch_first=True,
                dtype=torch.float32
            ) for _ in range(num_layers)
        ])
        
        # Input/output projections
        self.input_proj = nn.Linear(input_size, hidden_size, dtype=torch.float32)
        self.output_proj = nn.Linear(hidden_size, input_size, dtype=torch.float32)
        
        # Convergence controller
        self.convergence_controller = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2, dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 2, dtype=torch.float32),  # [continue, stop]
            nn.Softmax(dim=-1)
        )
        
        # State memory for multi-step processing
        self.register_buffer('prev_state', torch.zeros(1, 1, hidden_size))
        
    def forward(self, x: torch.Tensor, max_steps: int, convergence_threshold: float) -> Dict[str, torch.Tensor]:
        """
        Iterative processing with convergence detection
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to module's hidden space
        hidden = self.input_proj(x)
        
        # Track convergence
        convergence_history = []
        step_outputs = []
        
        for step in range(max_steps):
            prev_hidden = hidden.clone()
            
            # Apply transformer layers
            for layer in self.layers:
                hidden = layer(hidden)
            
            # Check convergence
            convergence_signal = self.convergence_controller(hidden.mean(dim=1))
            stop_probability = convergence_signal[:, 1].mean().item()
            
            # Calculate state change magnitude
            state_change = torch.norm(hidden - prev_hidden, dim=-1).mean().item()
            convergence_history.append(state_change)
            step_outputs.append({
                'hidden_state': hidden.clone(),
                'convergence_signal': stop_probability,
                'state_change': state_change,
                'step': step
            })
            
            # Early stopping conditions
            if stop_probability > 0.7 or state_change < convergence_threshold:
                break
                
        # Project back to original space
        output = self.output_proj(hidden)
        
        return {
            'output': output,
            'final_hidden': hidden,
            'num_steps': step + 1,
            'convergence_history': convergence_history,
            'step_outputs': step_outputs,
            'final_convergence': stop_probability
        }

class HModuleAbstractPlanning(HierarchicalModule):
    """
    H-module: High-level, slow, abstract planning
    Inspired by prefrontal cortex - strategic thinking
    """
    
    def __init__(self, input_size: int, config: HRMConfig):
        super().__init__(input_size, config.h_hidden_size, config.h_num_layers)
        self.config = config
        
        # Abstract planning components
        self.strategy_planner = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size * 2, dtype=torch.float32),
            nn.GELU(),
            nn.LayerNorm(self.hidden_size * 2, dtype=torch.float32),
            nn.Linear(self.hidden_size * 2, self.hidden_size, dtype=torch.float32)
        )
        
        # Goal decomposition
        self.goal_decomposer = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=max(1, self.hidden_size // 64),
            batch_first=True,
            dtype=torch.float32
        )
        
        # Abstract reasoning tracker
        self.reasoning_tracker = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=2,
            batch_first=True,
            dtype=torch.float32
        )
        
    def plan_strategy(self, problem_representation: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        High-level strategic planning for problem solving
        """
        # Strategic analysis
        strategy = self.strategy_planner(problem_representation)
        
        # Goal decomposition via self-attention
        goals, attention_weights = self.goal_decomposer(
            strategy, strategy, strategy
        )
        
        # Track reasoning progression
        reasoning_sequence, final_state = self.reasoning_tracker(goals)
        
        return {
            'strategy': strategy,
            'goals': goals,
            'reasoning_sequence': reasoning_sequence,
            'attention_weights': attention_weights,
            'final_reasoning_state': final_state
        }
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        H-module forward pass with strategic planning
        """
        # Run base hierarchical processing
        base_result = super().forward(
            x, 
            self.config.h_max_steps, 
            self.config.h_convergence_threshold
        )
        
        # Add strategic planning
        planning_result = self.plan_strategy(base_result['final_hidden'])
        
        # Combine results
        result = {**base_result, **planning_result}
        result['module_type'] = 'H-module'
        
        return result

class LModuleFastComputation(HierarchicalModule):
    """
    L-module: Low-level, fast, detailed computation
    Inspired by motor cortex - execution and refinement
    """
    
    def __init__(self, input_size: int, config: HRMConfig):
        super().__init__(input_size, config.l_hidden_size, config.l_num_layers)
        self.config = config
        
        # Fast computation components
        self.detail_processor = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size, dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size, dtype=torch.float32),
            nn.ReLU()
        )
        
        # Execution refinement
        self.execution_refiner = nn.Sequential(
            nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=1),
        )
        
        # Local optimization
        self.local_optimizer = nn.ModuleList([
            nn.Linear(self.hidden_size, self.hidden_size, dtype=torch.float32)
            for _ in range(3)
        ])
        
    def execute_computation(self, task_representation: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Fast, detailed computation and refinement
        """
        # Process details
        detailed = self.detail_processor(task_representation)
        
        # Refine execution (using conv for local interactions)
        batch_size, seq_len, hidden_size = detailed.shape
        detailed_conv = detailed.transpose(1, 2)  # (batch, hidden, seq)
        refined = self.execution_refiner(detailed_conv)
        refined = refined.transpose(1, 2)  # (batch, seq, hidden)
        
        # Local optimization steps
        optimized = refined
        optimization_steps = []
        
        for i, optimizer in enumerate(self.local_optimizer):
            prev_optimized = optimized.clone()
            optimized = optimizer(optimized) + optimized  # Residual connection
            
            # Track optimization progress
            improvement = torch.norm(optimized - prev_optimized, dim=-1).mean()
            optimization_steps.append({
                'step': i,
                'improvement': improvement.item(),
                'state': optimized.clone()
            })
        
        return {
            'detailed_computation': detailed,
            'refined_execution': refined,
            'optimized_result': optimized,
            'optimization_steps': optimization_steps,
            'total_improvement': sum(step['improvement'] for step in optimization_steps)
        }
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        L-module forward pass with fast computation
        """
        # Run base hierarchical processing
        base_result = super().forward(
            x, 
            self.config.l_max_steps, 
            self.config.l_convergence_threshold
        )
        
        # Add fast computation
        computation_result = self.execute_computation(base_result['final_hidden'])
        
        # Combine results
        result = {**base_result, **computation_result}
        result['module_type'] = 'L-module'
        
        return result

class HierarchicalConvergenceManager(nn.Module):
    """
    Manages the hierarchical convergence between H and L modules
    """
    
    def __init__(self, hidden_size: int, config: HRMConfig):
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size
        
        # H-L communication channels
        self.h_to_l_adapter = nn.Linear(config.h_hidden_size, config.l_hidden_size, dtype=torch.float32)
        self.l_to_h_adapter = nn.Linear(config.l_hidden_size, config.h_hidden_size, dtype=torch.float32)
        
        # Synchronization controller
        self.sync_controller = nn.Sequential(
            nn.Linear(config.h_hidden_size + config.l_hidden_size, hidden_size, dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden_size, 3, dtype=torch.float32),  # [continue_h, continue_l, converged]
            nn.Softmax(dim=-1)
        )
        
        # Convergence history tracking
        self.convergence_history = []
        
    def check_hierarchical_convergence(self, h_state: torch.Tensor, l_state: torch.Tensor) -> Dict[str, Any]:
        """
        Check if H and L modules have converged together
        """
        # Adapt states for comparison
        h_adapted = h_state.mean(dim=1)  # Global pool
        l_adapted = l_state.mean(dim=1)  # Global pool
        
        # Combine states
        combined = torch.cat([h_adapted, l_adapted], dim=-1)
        
        # Get convergence decision
        convergence_signal = self.sync_controller(combined)
        
        # Extract probabilities
        continue_h_prob = convergence_signal[:, 0].mean().item()
        continue_l_prob = convergence_signal[:, 1].mean().item()
        converged_prob = convergence_signal[:, 2].mean().item()
        
        # Calculate inter-module alignment
        h_norm = F.normalize(h_adapted, dim=-1)
        l_norm = F.normalize(self.l_to_h_adapter(l_adapted), dim=-1)
        alignment = F.cosine_similarity(h_norm, l_norm, dim=-1).mean().item()
        
        return {
            'continue_h': continue_h_prob,
            'continue_l': continue_l_prob,
            'converged': converged_prob,
            'alignment': alignment,
            'should_continue_h': continue_h_prob > 0.5,
            'should_continue_l': continue_l_prob > 0.5,
            'is_converged': converged_prob > 0.7 and alignment > 0.8
        }
    
    def coordinate_modules(self, h_output: Dict, l_output: Dict) -> Dict[str, Any]:
        """
        Coordinate the interaction between H and L modules
        """
        # Extract final states
        h_state = h_output['final_hidden']
        l_state = l_output['final_hidden']
        
        # Check convergence
        convergence_status = self.check_hierarchical_convergence(h_state, l_state)
        
        # Create coordinated output
        h_to_l_signal = self.h_to_l_adapter(h_state)
        l_to_h_signal = self.l_to_h_adapter(l_state)
        
        return {
            'h_output': h_output,
            'l_output': l_output,
            'convergence_status': convergence_status,
            'h_to_l_signal': h_to_l_signal,
            'l_to_h_signal': l_to_h_signal,
            'coordination_complete': convergence_status['is_converged']
        }

class HRMEnhancedSEDD(nn.Module):
    """
    HRM-Enhanced SmolLM-SEDD Model
    Integrates Hierarchical Reasoning Model with our neurosymbolic diffusion architecture
    
    Key HRM Features:
    - Separate H/L module initialization (following HRM paper's checkpoint strategy)
    - No pre-training required for reasoning modules
    - Early stopping support to prevent overfitting
    """
    
    def __init__(self, model_name: str = "HuggingFaceTB/SmolLM2-135M", 
                 load_hrm_checkpoint: Optional[str] = None,
                 separate_module_init: bool = True):
        super().__init__()
        
        print("🧠 Loading HRM-Enhanced SmolLM-SEDD...")
        
        # Load base SmolLM
        self.smollm = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            cache_dir="/fast/huggingface"
        )
        
        # Freeze SmolLM weights (following HRM's approach)
        for param in self.smollm.parameters():
            param.requires_grad = False
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir="/fast/huggingface"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Model dimensions
        self.hidden_size = self.smollm.config.hidden_size
        self.vocab_size = self.smollm.config.vocab_size
        
        # HRM configuration
        self.hrm_config = HRMConfig()
        
        # Initialize hierarchical modules with separate checkpoints (HRM approach)
        if separate_module_init:
            print("🔧 Using HRM-style separate module initialization...")
            self._initialize_modules_separately()
        else:
            self._initialize_modules_together()
        
        # Enhanced diffusion head (benefits from hierarchical processing)
        self.diffusion_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size * 2, dtype=torch.float32),
            nn.GELU(),
            nn.LayerNorm(self.hidden_size * 2, dtype=torch.float32),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size * 2, self.hidden_size, dtype=torch.float32),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.vocab_size, dtype=torch.float32)
        )
        
        # Load HRM checkpoint if provided (separate from base model)
        if load_hrm_checkpoint:
            self.load_hrm_state(load_hrm_checkpoint)
        
        # Training state tracking (for early stopping like HRM paper suggests)
        self.training_accuracy = 0.0
        self.last_checkpoint_step = 0
        self.early_stopping_threshold = 0.98  # Stop before 100% to prevent overfitting
        
        print("✅ HRM-Enhanced model initialized")
        print(f"📊 H-module: {self.hrm_config.h_hidden_size}d, {self.hrm_config.h_num_layers} layers")
        print(f"📊 L-module: {self.hrm_config.l_hidden_size}d, {self.hrm_config.l_num_layers} layers")
        print(f"🎯 Early stopping threshold: {self.early_stopping_threshold:.1%}")
    
    def _initialize_modules_separately(self):
        """
        Initialize H and L modules separately, following HRM paper's approach
        of having different initialization strategies for different reasoning phases
        """
        # H-module: Conservative initialization for abstract planning
        self.h_module = HModuleAbstractPlanning(self.hidden_size, self.hrm_config)
        with torch.no_grad():
            for name, param in self.h_module.named_parameters():
                if 'weight' in name:
                    # Xavier initialization for planning stability
                    nn.init.xavier_normal_(param, gain=0.5)
                elif 'bias' in name:
                    nn.init.zeros_(param)
        
        # L-module: More aggressive initialization for fast computation
        self.l_module = LModuleFastComputation(self.hidden_size, self.hrm_config)
        with torch.no_grad():
            for name, param in self.l_module.named_parameters():
                if 'weight' in name:
                    # Normal initialization for execution speed
                    nn.init.normal_(param, std=0.02)
                elif 'bias' in name:
                    nn.init.zeros_(param)
        
        # Convergence manager: Balanced initialization
        self.convergence_manager = HierarchicalConvergenceManager(self.hidden_size, self.hrm_config)
        with torch.no_grad():
            for name, param in self.convergence_manager.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
    
    def _initialize_modules_together(self):
        """Standard initialization for all modules together"""
        self.h_module = HModuleAbstractPlanning(self.hidden_size, self.hrm_config)
        self.l_module = LModuleFastComputation(self.hidden_size, self.hrm_config)
        self.convergence_manager = HierarchicalConvergenceManager(self.hidden_size, self.hrm_config)
    
    def save_hrm_checkpoint(self, path: str, step: int, accuracy: float):
        """
        Save HRM-specific checkpoint (separate from base model)
        Following HRM paper's recommendation for early stopping
        """
        checkpoint = {
            'step': step,
            'accuracy': accuracy,
            'h_module_state_dict': self.h_module.state_dict(),
            'l_module_state_dict': self.l_module.state_dict(),
            'convergence_manager_state_dict': self.convergence_manager.state_dict(),
            'diffusion_head_state_dict': self.diffusion_head.state_dict(),
            'hrm_config': self.hrm_config,
            'training_accuracy': self.training_accuracy,
            'early_stopping_threshold': self.early_stopping_threshold
        }
        
        torch.save(checkpoint, path)
        print(f"💾 HRM checkpoint saved: {path} (step {step}, accuracy {accuracy:.3f})")
        self.last_checkpoint_step = step
    
    def load_hrm_state(self, path: str):
        """Load HRM-specific state (separate from base model)"""
        try:
            checkpoint = torch.load(path, map_location='cpu')
            
            self.h_module.load_state_dict(checkpoint['h_module_state_dict'])
            self.l_module.load_state_dict(checkpoint['l_module_state_dict'])
            self.convergence_manager.load_state_dict(checkpoint['convergence_manager_state_dict'])
            self.diffusion_head.load_state_dict(checkpoint['diffusion_head_state_dict'])
            
            self.training_accuracy = checkpoint.get('training_accuracy', 0.0)
            self.last_checkpoint_step = checkpoint.get('step', 0)
            self.early_stopping_threshold = checkpoint.get('early_stopping_threshold', 0.98)
            
            print(f"✅ HRM state loaded from {path}")
            print(f"📊 Last checkpoint: step {self.last_checkpoint_step}, accuracy {self.training_accuracy:.3f}")
            
        except Exception as e:
            print(f"⚠️ Could not load HRM checkpoint {path}: {e}")
    
    def should_early_stop(self, current_accuracy: float) -> bool:
        """
        Determine if training should stop early to prevent overfitting
        Following HRM paper's recommendation for numerical stability
        """
        self.training_accuracy = current_accuracy
        
        if current_accuracy >= self.early_stopping_threshold:
            print(f"🛑 Early stopping triggered: accuracy {current_accuracy:.3f} >= threshold {self.early_stopping_threshold:.3f}")
            return True
        
        return False
    
    def get_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get SmolLM embeddings"""
        with torch.no_grad():
            embeddings = self.smollm.get_input_embeddings()(input_ids)
            outputs = self.smollm.model(inputs_embeds=embeddings)
            return outputs.last_hidden_state.to(torch.float32)
    
    def hierarchical_reasoning(self, hidden_states: torch.Tensor) -> Dict[str, Any]:
        """
        Apply hierarchical reasoning with H and L modules
        """
        total_start_time = time.time()
        
        # Initialize tracking
        reasoning_trace = {
            'h_iterations': [],
            'l_iterations': [],
            'coordination_steps': []
        }
        
        # Initial processing
        h_input = hidden_states
        l_input = hidden_states
        
        max_coordination_steps = 5
        
        for coord_step in range(max_coordination_steps):
            step_start_time = time.time()
            
            # H-module: Abstract planning
            h_result = self.h_module(h_input)
            
            # L-module: Fast computation  
            l_result = self.l_module(l_input)
            
            # Coordinate modules
            coordination = self.convergence_manager.coordinate_modules(h_result, l_result)
            
            # Track this coordination step
            step_time = time.time() - step_start_time
            coordination_info = {
                'step': coord_step,
                'h_steps': h_result['num_steps'],
                'l_steps': l_result['num_steps'],
                'convergence_status': coordination['convergence_status'],
                'step_time': step_time
            }
            reasoning_trace['coordination_steps'].append(coordination_info)
            
            # Check if converged
            if coordination['coordination_complete']:
                print(f"🎯 Hierarchical convergence achieved at step {coord_step}")
                break
            
            # Update inputs for next iteration (cross-module communication)
            h_input = hidden_states + 0.1 * coordination['l_to_h_signal']
            l_input = hidden_states + 0.1 * coordination['h_to_l_signal']
        
        # Final combined representation
        final_h_state = coordination['h_output']['output']
        final_l_state = coordination['l_output']['output']
        
        # Combine H and L outputs (weighted by their confidence)
        h_confidence = coordination['h_output']['final_convergence']
        l_confidence = coordination['l_output']['final_convergence']
        total_confidence = h_confidence + l_confidence + 1e-8
        
        combined_output = (
            (h_confidence / total_confidence) * final_h_state +
            (l_confidence / total_confidence) * final_l_state
        )
        
        total_time = time.time() - total_start_time
        
        return {
            'enhanced_hidden_states': combined_output,
            'h_result': coordination['h_output'],
            'l_result': coordination['l_output'],
            'reasoning_trace': reasoning_trace,
            'total_reasoning_time': total_time,
            'total_h_steps': sum(step['h_steps'] for step in reasoning_trace['coordination_steps']),
            'total_l_steps': sum(step['l_steps'] for step in reasoning_trace['coordination_steps']),
            'convergence_achieved': coordination['coordination_complete']
        }
    
    def forward(self, input_ids: torch.Tensor, timesteps: Optional[torch.Tensor] = None, labels: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """
        Forward pass with hierarchical reasoning
        """
        # Get base embeddings
        hidden_states = self.get_embeddings(input_ids)
        
        # Apply hierarchical reasoning
        reasoning_result = self.hierarchical_reasoning(hidden_states)
        
        # Generate logits via diffusion head
        enhanced_hidden = reasoning_result['enhanced_hidden_states']
        logits = self.diffusion_head(enhanced_hidden)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                labels.view(-1),
                ignore_index=-100
            )
        
        return {
            'logits': logits,
            'loss': loss,
            'reasoning_result': reasoning_result,
            'hierarchical_steps': reasoning_result['total_h_steps'] + reasoning_result['total_l_steps'],
            'reasoning_time': reasoning_result['total_reasoning_time'],
            'convergence_achieved': reasoning_result['convergence_achieved']
        }
    
    @torch.no_grad()
    def generate_with_hrm(
        self, 
        prompt: str, 
        max_length: int = 50,
        temperature: float = 0.8,
        show_reasoning: bool = True
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate text with HRM hierarchical reasoning
        """
        device = next(self.parameters()).device
        start_time = time.time()
        
        # Tokenize
        tokens = self.tokenizer(prompt, return_tensors="pt").to(device)
        input_ids = tokens["input_ids"]
        
        generated_ids = input_ids.clone()
        generation_trace = []
        
        for step in range(max_length):
            step_start = time.time()
            
            # Forward pass with HRM
            outputs = self.forward(generated_ids)
            
            # Sample next token
            logits = outputs['logits'][:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            generated_ids = torch.cat([generated_ids, next_token], dim=1)
            
            # Track reasoning for this step
            if show_reasoning:
                step_time = time.time() - step_start
                generation_trace.append({
                    'step': step,
                    'hierarchical_steps': outputs['hierarchical_steps'],
                    'reasoning_time': outputs['reasoning_time'],
                    'convergence_achieved': outputs['convergence_achieved'],
                    'step_time': step_time
                })
            
            # Stop at EOS
            if next_token.item() == self.tokenizer.eos_token_id:
                break
        
        # Decode
        generated_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        
        # Calculate statistics
        total_time = time.time() - start_time
        tokens_generated = generated_ids.shape[1] - input_ids.shape[1]
        
        total_hierarchical_steps = sum(trace['hierarchical_steps'] for trace in generation_trace)
        total_reasoning_time = sum(trace['reasoning_time'] for trace in generation_trace)
        convergence_rate = sum(trace['convergence_achieved'] for trace in generation_trace) / len(generation_trace) if generation_trace else 0
        
        stats = {
            'tokens_generated': tokens_generated,
            'total_time': total_time,
            'tokens_per_second': tokens_generated / total_time if total_time > 0 else 0,
            'total_hierarchical_steps': total_hierarchical_steps,
            'total_reasoning_time': total_reasoning_time,
            'convergence_rate': convergence_rate,
            'average_steps_per_token': total_hierarchical_steps / tokens_generated if tokens_generated > 0 else 0,
            'reasoning_efficiency': total_reasoning_time / total_time if total_time > 0 else 0,
            'generation_trace': generation_trace if show_reasoning else None
        }
        
        return generated_text, stats

def main():
    """Test the HRM-Enhanced SEDD model"""
    
    print("🚀 Testing HRM-Enhanced SmolLM-SEDD")
    
    # Initialize model
    model = HRMEnhancedSEDD()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Test prompts focusing on mathematical reasoning
    test_prompts = [
        "What is 15 + 27?",
        "A train travels 60 miles in 2 hours. What is its speed?",
        "Solve for x: 2x + 5 = 13",
        "Find the area of a rectangle with length 8 and width 5"
    ]
    
    print(f"\n📊 Testing on {len(test_prompts)} mathematical reasoning prompts...")
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n🧮 Test {i}: {prompt}")
        
        try:
            generated_text, stats = model.generate_with_hrm(
                prompt=prompt,
                max_length=30,
                temperature=0.1,  # Low temperature for mathematical precision
                show_reasoning=True
            )
            
            print(f"💭 Generated: {generated_text}")
            print(f"🧠 Hierarchical Steps: {stats['total_hierarchical_steps']}")
            print(f"🎯 Convergence Rate: {stats['convergence_rate']:.2%}")
            print(f"⚡ Reasoning Efficiency: {stats['reasoning_efficiency']:.2%}")
            print(f"⏱️  Generation Speed: {stats['tokens_per_second']:.1f} tokens/sec")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print(f"\n✅ HRM-Enhanced SEDD testing complete!")

if __name__ == "__main__":
    main()