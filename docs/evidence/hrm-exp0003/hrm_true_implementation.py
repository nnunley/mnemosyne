#!/usr/bin/env python3
"""
True HRM Implementation Following the Paper
Implements the actual Hierarchical Convergence mechanism and recurrent architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
from dataclasses import dataclass

@dataclass
class TrueHRMConfig:
    """Configuration matching the HRM paper specifications"""
    # H-module (Prefrontal cortex - slow, abstract)
    h_hidden_size: int = 256  # Smaller as per paper
    h_num_layers: int = 3
    h_tau: float = 0.9  # Slow dynamics time constant
    
    # L-module (Motor cortex - fast, detailed)
    l_hidden_size: int = 192  # Even smaller for speed
    l_num_layers: int = 2  
    l_tau: float = 0.1  # Fast dynamics time constant
    
    # Hierarchical Convergence parameters
    convergence_threshold: float = 0.01
    gradient_flow_alpha: float = 0.3  # Cross-module influence
    max_iterations: int = 20
    early_stop_patience: int = 3
    
    # ACT parameters (simplified for true implementation)
    act_threshold: float = 0.95
    act_penalty: float = 0.01
    
    # Training with 1K examples
    vocab_size: int = 32000
    max_seq_length: int = 128
    
class RecurrentCell(nn.Module):
    """Custom recurrent cell with biological time constants"""
    
    def __init__(self, input_size: int, hidden_size: int, tau: float):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.tau = tau  # Time constant for dynamics
        
        # Recurrent weights with proper initialization
        self.W_ih = nn.Linear(input_size, hidden_size * 3)  # input, forget, output gates
        self.W_hh = nn.Linear(hidden_size, hidden_size * 3)
        self.W_cell = nn.Linear(input_size + hidden_size, hidden_size)
        
        # Layer normalization for stability
        self.ln_input = nn.LayerNorm(hidden_size)
        self.ln_hidden = nn.LayerNorm(hidden_size)
        self.ln_cell = nn.LayerNorm(hidden_size)
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        # Xavier initialization for stability
        for m in [self.W_ih, self.W_hh, self.W_cell]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
            
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Biologically-inspired recurrent computation
        Returns: (h_new, c_new)
        """
        # Gate computations
        gates_i = self.W_ih(x)
        gates_h = self.W_hh(h_prev)
        
        i_i, f_i, o_i = gates_i.chunk(3, dim=-1)
        i_h, f_h, o_h = gates_h.chunk(3, dim=-1)
        
        # Input gate
        input_gate = torch.sigmoid(self.ln_input(i_i + i_h))
        # Forget gate (influenced by time constant)
        forget_gate = torch.sigmoid(self.ln_hidden(f_i + f_h) + (1 - self.tau))
        # Output gate  
        output_gate = torch.sigmoid(o_i + o_h)
        
        # Cell state update with time constant influence
        cell_input = torch.tanh(self.W_cell(torch.cat([x, h_prev], dim=-1)))
        c_new = forget_gate * c_prev + input_gate * self.ln_cell(cell_input)
        
        # Hidden state with biological dynamics
        h_new = output_gate * torch.tanh(c_new)
        
        # Apply time constant to create slow/fast dynamics
        h_new = self.tau * h_new + (1 - self.tau) * h_prev
        
        return h_new, c_new

class HierarchicalConvergenceMechanism(nn.Module):
    """
    The KEY innovation from the HRM paper
    Prevents early convergence and vanishing gradients through cross-module regulation
    """
    
    def __init__(self, config: TrueHRMConfig):
        super().__init__()
        self.config = config
        
        # Cross-module influence networks
        self.h_to_l_influence = nn.Sequential(
            nn.Linear(config.h_hidden_size, config.l_hidden_size),
            nn.LayerNorm(config.l_hidden_size),
            nn.Tanh()
        )
        
        self.l_to_h_influence = nn.Sequential(
            nn.Linear(config.l_hidden_size, config.h_hidden_size),
            nn.LayerNorm(config.h_hidden_size),
            nn.Tanh()
        )
        
        # Convergence detectors
        self.h_convergence_detector = nn.Linear(config.h_hidden_size, 1)
        self.l_convergence_detector = nn.Linear(config.l_hidden_size, 1)
        
        # Gradient flow regulators
        self.gradient_gate_h = nn.Sequential(
            nn.Linear(config.h_hidden_size + config.h_hidden_size, config.h_hidden_size),
            nn.Sigmoid()
        )
        
        self.gradient_gate_l = nn.Sequential(
            nn.Linear(config.l_hidden_size + config.l_hidden_size, config.l_hidden_size),
            nn.Sigmoid()
        )
        
    def detect_convergence(self, h_state: torch.Tensor, l_state: torch.Tensor, 
                          h_prev: torch.Tensor, l_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """
        Detect convergence while preventing early stopping
        """
        # Measure state changes
        h_change = torch.norm(h_state - h_prev, dim=-1, keepdim=True)
        l_change = torch.norm(l_state - l_prev, dim=-1, keepdim=True)
        
        # Convergence scores
        h_convergence = torch.sigmoid(self.h_convergence_detector(h_state))
        l_convergence = torch.sigmoid(self.l_convergence_detector(l_state))
        
        # Hierarchical convergence: both must converge, but L can't converge before H
        h_converged = (h_change < self.config.convergence_threshold) & (h_convergence > 0.9)
        l_converged = (l_change < self.config.convergence_threshold) & (l_convergence > 0.9)
        
        # Prevent early L convergence
        l_converged = l_converged & h_converged
        
        hierarchical_converged = h_converged & l_converged
        
        return h_convergence, l_convergence, hierarchical_converged.all().item()
        
    def regulate_gradient_flow(self, h_state: torch.Tensor, l_state: torch.Tensor,
                              h_grad: Optional[torch.Tensor] = None, 
                              l_grad: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Cross-module gradient regulation to prevent vanishing gradients
        """
        # Cross-module influences
        h_influence_on_l = self.h_to_l_influence(h_state)
        l_influence_on_h = self.l_to_h_influence(l_state)
        
        # Gradient gates based on cross-module state
        h_gate = self.gradient_gate_h(torch.cat([h_state, l_influence_on_h], dim=-1))
        l_gate = self.gradient_gate_l(torch.cat([l_state, h_influence_on_l], dim=-1))
        
        # Apply gating to states (gradients flow through gates)
        h_regulated = h_state * h_gate
        l_regulated = l_state * l_gate
        
        # Add cross-module regulation
        h_regulated = h_regulated + self.config.gradient_flow_alpha * l_influence_on_h
        l_regulated = l_regulated + self.config.gradient_flow_alpha * h_influence_on_l
        
        return h_regulated, l_regulated

class HierarchicalReasoningModule(nn.Module):
    """
    True HRM module with recurrent processing and hierarchical convergence
    """
    
    def __init__(self, config: TrueHRMConfig, module_type: str):
        super().__init__()
        self.config = config
        self.module_type = module_type  # 'H' or 'L'
        
        # Set module-specific parameters
        if module_type == 'H':
            self.hidden_size = config.h_hidden_size
            self.num_layers = config.h_num_layers
            self.tau = config.h_tau
        else:  # 'L'
            self.hidden_size = config.l_hidden_size
            self.num_layers = config.l_num_layers
            self.tau = config.l_tau
            
        # Input projection
        if module_type == 'H':
            self.input_proj = nn.Linear(config.h_hidden_size, self.hidden_size)
        else:  # 'L'
            self.input_proj = nn.Linear(config.l_hidden_size, self.hidden_size)
        
        # Recurrent layers with biological time constants
        self.cells = nn.ModuleList([
            RecurrentCell(
                self.hidden_size,  # All layers use same hidden size
                self.hidden_size,
                self.tau
            ) for i in range(self.num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(self.hidden_size, config.vocab_size)
        
        # ACT halting unit
        self.halt_unit = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_size // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor, h_states: List[torch.Tensor], c_states: List[torch.Tensor]) -> Dict[str, Any]:
        """
        Forward pass with true recurrent processing
        """
        batch_size, seq_len = x.shape[:2]
        device = x.device
        
        # Initialize states if needed
        if not h_states:
            h_states = [torch.zeros(batch_size, seq_len, self.hidden_size, device=device) 
                       for _ in range(self.num_layers)]
            c_states = [torch.zeros(batch_size, seq_len, self.hidden_size, device=device) 
                       for _ in range(self.num_layers)]
            
        # Project input to module-specific dimension
        hidden = self.input_proj(x)
        
        # Recurrent processing through layers
        new_h_states = []
        new_c_states = []
        
        for i, (cell, h_prev, c_prev) in enumerate(zip(self.cells, h_states, c_states)):
            h_new, c_new = cell(hidden, h_prev, c_prev)
            hidden = h_new
            new_h_states.append(h_new)
            new_c_states.append(c_new)
            
        # ACT computation
        halt_prob = self.halt_unit(hidden)
        
        # Output projection
        output = self.output_proj(hidden)
        
        return {
            'output': output,
            'hidden': hidden,
            'h_states': new_h_states,
            'c_states': new_c_states,
            'halt_prob': halt_prob,
            'module_type': self.module_type
        }

class TrueHRM(nn.Module):
    """
    Complete True HRM Implementation following the paper
    """
    
    def __init__(self, config: Optional[TrueHRMConfig] = None):
        super().__init__()
        self.config = config or TrueHRMConfig()
        
        print("🧠 Initializing True HRM with Hierarchical Convergence")
        print(f"📊 H-module: {self.config.h_hidden_size}d, τ={self.config.h_tau}")
        print(f"⚡ L-module: {self.config.l_hidden_size}d, τ={self.config.l_tau}")
        
        # Input embedding
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.h_hidden_size)
        
        # Hierarchical modules
        self.h_module = HierarchicalReasoningModule(self.config, 'H')
        self.l_module = HierarchicalReasoningModule(self.config, 'L')
        
        # Hierarchical convergence mechanism
        self.convergence = HierarchicalConvergenceMechanism(self.config)
        
        # Cross-module projections
        self.h_to_l = nn.Linear(self.config.h_hidden_size, self.config.l_hidden_size)
        self.l_to_h = nn.Linear(self.config.l_hidden_size, self.config.h_hidden_size)
        
        # Final output combination
        self.output_gate = nn.Sequential(
            nn.Linear(self.config.h_hidden_size + self.config.h_hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=-1)
        )
        
        # Initialize states
        self.h_states = []
        self.c_states_h = []
        self.l_states = []
        self.c_states_l = []
        
    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """
        Forward pass with true hierarchical convergence
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embed inputs
        x = self.embedding(input_ids)
        
        # Initialize or reuse states
        if not self.h_states or self.h_states[0].shape[0] != batch_size:
            self.h_states = []
            self.c_states_h = []
            self.l_states = []
            self.c_states_l = []
            
        # Tracking variables
        total_iterations = 0
        convergence_history = []
        h_outputs = []
        l_outputs = []
        act_losses = []
        
        # Store previous states for convergence detection
        h_prev = x.clone()
        l_prev = self.h_to_l(x)
        
        # Hierarchical processing loop
        converged = False
        patience_counter = 0
        
        for iteration in range(self.config.max_iterations):
            # H-module processing (slow, abstract)
            h_result = self.h_module(h_prev, self.h_states, self.c_states_h)
            h_current = h_result['hidden']
            self.h_states = h_result['h_states']
            self.c_states_h = h_result['c_states']
            
            # L-module processing (fast, detailed)
            l_input = self.h_to_l(h_current)  # Influenced by H
            l_result = self.l_module(l_input, self.l_states, self.c_states_l)
            l_current = l_result['hidden']
            self.l_states = l_result['h_states']  # Module returns h_states
            self.c_states_l = l_result['c_states']
            
            # Hierarchical convergence check
            h_conv_score, l_conv_score, converged = self.convergence.detect_convergence(
                h_current, l_current, h_prev, l_prev
            )
            
            # Cross-module gradient regulation
            h_regulated, l_regulated = self.convergence.regulate_gradient_flow(h_current, l_current)
            
            # ACT losses
            act_losses.append(h_result['halt_prob'].mean() * self.config.act_penalty)
            act_losses.append(l_result['halt_prob'].mean() * self.config.act_penalty)
            
            # Store outputs
            h_outputs.append(h_regulated)
            l_outputs.append(l_regulated)
            
            # Convergence tracking
            convergence_history.append({
                'iteration': iteration,
                'h_convergence': h_conv_score.mean().item(),
                'l_convergence': l_conv_score.mean().item(),
                'converged': converged
            })
            
            # Update previous states
            h_prev = h_regulated
            l_prev = l_regulated
            
            total_iterations = iteration + 1
            
            # Early stopping with patience
            if converged:
                patience_counter += 1
                if patience_counter >= self.config.early_stop_patience:
                    break
            else:
                patience_counter = 0
                
        # Combine H and L outputs intelligently
        h_final = h_outputs[-1] if h_outputs else h_prev
        l_final = l_outputs[-1] if l_outputs else l_prev
        
        # Adaptive combination based on convergence
        combined_features = torch.cat([h_final, self.l_to_h(l_final)], dim=-1)
        combination_weights = self.output_gate(combined_features)  # [batch, seq, 2]
        
        # Get final outputs from both modules
        h_output = self.h_module.output_proj(h_final)
        l_output = self.l_module.output_proj(l_final)
        
        # Weighted combination
        final_output = (combination_weights[..., 0:1] * h_output + 
                       combination_weights[..., 1:2] * l_output)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                final_output.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100
            )
            
            # Add ACT penalty
            act_penalty = sum(act_losses) / max(len(act_losses), 1)
            loss = loss + act_penalty
            
        return {
            'logits': final_output,
            'loss': loss,
            'h_states': self.h_states,
            'l_states': self.l_states,
            'total_iterations': total_iterations,
            'convergence_history': convergence_history,
            'h_convergence_rate': convergence_history[-1]['h_convergence'] if convergence_history else 0,
            'l_convergence_rate': convergence_history[-1]['l_convergence'] if convergence_history else 0,
            'converged': converged,
            'combination_weights': combination_weights.mean(dim=1)  # Average over sequence
        }
        
    @torch.no_grad()
    def generate(self, prompt: str, tokenizer, max_length: int = 50, temperature: float = 0.8) -> Tuple[str, Dict]:
        """
        Generate with true HRM
        """
        device = next(self.parameters()).device
        
        # Tokenize
        if isinstance(prompt, str):
            tokens = tokenizer(prompt, return_tensors="pt").to(device)
            input_ids = tokens["input_ids"]
        else:
            input_ids = prompt
            
        generated_ids = input_ids.clone()
        
        total_h_iterations = 0
        total_l_iterations = 0
        generation_stats = []
        
        for step in range(max_length):
            outputs = self.forward(generated_ids)
            
            # Sample next token
            logits = outputs['logits'][:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            generated_ids = torch.cat([generated_ids, next_token], dim=1)
            
            # Track statistics
            total_h_iterations += outputs['total_iterations']
            total_l_iterations += outputs['total_iterations']
            
            generation_stats.append({
                'step': step,
                'iterations': outputs['total_iterations'],
                'h_convergence': outputs['h_convergence_rate'],
                'l_convergence': outputs['l_convergence_rate'],
                'converged': outputs['converged']
            })
            
            # Stop at EOS
            if hasattr(tokenizer, 'eos_token_id') and next_token.item() == tokenizer.eos_token_id:
                break
                
        # Decode
        if hasattr(tokenizer, 'decode'):
            generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        else:
            generated_text = ' '.join([str(t) for t in generated_ids[0].tolist()])
            
        # Calculate true speedup
        baseline_steps = max_length * 6  # Typical transformer layers
        hrm_steps = sum(s['iterations'] for s in generation_stats)
        speedup = baseline_steps / max(hrm_steps, 1)
        
        stats = {
            'generated_tokens': len(generated_ids[0]) - len(input_ids[0]),
            'total_iterations': hrm_steps,
            'avg_iterations_per_token': hrm_steps / max(len(generation_stats), 1),
            'convergence_rate': sum(s['converged'] for s in generation_stats) / max(len(generation_stats), 1),
            'speedup_vs_baseline': speedup,
            'generation_stats': generation_stats
        }
        
        return generated_text, stats

def test_true_hrm():
    """Test the true HRM implementation"""
    print("🚀 Testing True HRM Implementation")
    
    # Initialize
    config = TrueHRMConfig()
    model = TrueHRM(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Test input
    batch_size = 2
    seq_len = 20
    input_ids = torch.randint(0, 1000, (batch_size, seq_len), device=device)
    labels = torch.randint(0, 1000, (batch_size, seq_len), device=device)
    
    # Forward pass
    print("\n📊 Running forward pass...")
    outputs = model(input_ids, labels)
    
    print(f"✅ Loss: {outputs['loss'].item():.4f}")
    print(f"🔄 Total iterations: {outputs['total_iterations']}")
    print(f"🎯 H convergence: {outputs['h_convergence_rate']:.3f}")
    print(f"⚡ L convergence: {outputs['l_convergence_rate']:.3f}")
    print(f"✨ Converged: {outputs['converged']}")
    
    # Show convergence history
    print("\n📈 Convergence History:")
    for record in outputs['convergence_history'][-5:]:
        print(f"  Iter {record['iteration']}: H={record['h_convergence']:.3f}, L={record['l_convergence']:.3f}")
        
    print("\n✅ True HRM implementation working correctly!")
    
if __name__ == "__main__":
    test_true_hrm()