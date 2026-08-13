#!/usr/bin/env python3
"""
Progressive Weight Averaging (PWA) for specialized math models
"""

import torch
import torch.nn as nn
import os
import json
import subprocess
import sys
from typing import Dict, List
import mlflow

def install_dependencies():
    """Install required packages"""
    print("📦 Installing dependencies...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "torch==2.0.1", "mlflow"
    ])

class PWAMathMerger:
    """Progressive Weight Averaging for math domain models"""
    
    def __init__(self):
        self.domains = ["arithmetic", "word_problems", "algebra", "geometry"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🧮 PWA Math Merger initialized on {self.device}")
    
    def load_domain_model(self, domain: str) -> Dict[str, torch.Tensor]:
        """Load a domain-specific trained model"""
        checkpoint_path = f"/fast/checkpoints/{domain}/specialized_model.pt"
        
        if os.path.exists(checkpoint_path):
            print(f"✅ Loading {domain} model from {checkpoint_path}")
            return torch.load(checkpoint_path, map_location=self.device)
        else:
            print(f"❌ {domain} model not found at {checkpoint_path}")
            return None
    
    def calculate_domain_weights(self, domain_losses: Dict[str, float]) -> Dict[str, float]:
        """Calculate PWA weights based on domain performance"""
        
        # Convert losses to performance scores (lower loss = higher weight)
        performance_scores = {}
        total_performance = 0
        
        for domain, loss in domain_losses.items():
            # Use inverse of loss for weight calculation
            score = 1.0 / (loss + 1e-6)  # Add small epsilon to avoid division by zero
            performance_scores[domain] = score
            total_performance += score
        
        # Normalize to sum to 1.0
        weights = {}
        for domain, score in performance_scores.items():
            weights[domain] = score / total_performance
        
        return weights
    
    def progressive_weight_averaging(self, models: Dict[str, Dict[str, torch.Tensor]], 
                                   weights: Dict[str, float]) -> Dict[str, torch.Tensor]:
        """Perform progressive weight averaging"""
        
        print("\n🔄 Performing Progressive Weight Averaging...")
        
        # Initialize merged model with first available model structure
        first_model = next(iter(models.values()))
        merged_model = {}
        
        for param_name, param_tensor in first_model.items():
            merged_model[param_name] = torch.zeros_like(param_tensor)
        
        # Progressive averaging
        for domain, model_state in models.items():
            weight = weights[domain]
            print(f"  📊 {domain}: weight = {weight:.3f}")
            
            for param_name, param_tensor in model_state.items():
                merged_model[param_name] += weight * param_tensor
        
        return merged_model
    
    def adaptive_layer_merging(self, models: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Adaptive layer-wise merging based on layer importance"""
        
        print("\n🧠 Performing Adaptive Layer Merging...")
        
        # Layer importance for different math domains
        layer_importance = {
            "arithmetic": {
                "0.weight": 0.4,  # Input processing - very important for arithmetic
                "2.weight": 0.3,  # Layer norm - important for stability
                "4.weight": 0.2,  # Middle layer - moderate importance
                "6.weight": 0.1   # Output layer - less domain-specific
            },
            "word_problems": {
                "0.weight": 0.2,  # Input processing - moderate
                "2.weight": 0.3,  # Layer norm - important for complex reasoning
                "4.weight": 0.4,  # Middle layer - most important for reasoning
                "6.weight": 0.1   # Output layer
            },
            "algebra": {
                "0.weight": 0.3,  # Input processing - important for symbolic understanding
                "2.weight": 0.2,  # Layer norm
                "4.weight": 0.3,  # Middle layer - important for manipulation
                "6.weight": 0.2   # Output layer - important for symbolic output
            },
            "geometry": {
                "0.weight": 0.2,  # Input processing
                "2.weight": 0.3,  # Layer norm - important for spatial reasoning
                "4.weight": 0.4,  # Middle layer - most important for spatial concepts
                "6.weight": 0.1   # Output layer
            }
        }
        
        # Initialize merged model
        first_model = next(iter(models.values()))
        merged_model = {}
        
        for param_name, param_tensor in first_model.items():
            merged_model[param_name] = torch.zeros_like(param_tensor)
            
            # Find which layer this parameter belongs to
            layer_weights = {}
            total_weight = 0
            
            for domain, model_state in models.items():
                # Get layer-specific importance
                importance = 0.25  # default equal weight
                for layer_key, importance_val in layer_importance[domain].items():
                    if layer_key in param_name:
                        importance = importance_val
                        break
                
                layer_weights[domain] = importance
                total_weight += importance
            
            # Normalize weights
            for domain in layer_weights:
                layer_weights[domain] /= total_weight
            
            # Weighted average for this parameter
            for domain, model_state in models.items():
                weight = layer_weights[domain]
                merged_model[param_name] += weight * model_state[param_name]
            
            # Log layer-specific weights
            if "0.weight" in param_name:
                print(f"  🎛️  Input layer weights: {layer_weights}")
            elif "6.weight" in param_name:
                print(f"  🎯 Output layer weights: {layer_weights}")
        
        return merged_model
    
    def merge_models(self, method: str = "performance_weighted") -> Dict[str, torch.Tensor]:
        """Main function to merge specialized models"""
        
        print(f"\n🚀 Starting PWA Model Merging (method: {method})")
        print("=" * 70)
        
        # Load all domain models
        models = {}
        domain_losses = {}
        
        for domain in self.domains:
            model_state = self.load_domain_model(domain)
            if model_state is not None:
                models[domain] = model_state
                # Mock domain losses (in real scenario, load from MLflow)
                domain_losses[domain] = {
                    "arithmetic": 2.1,
                    "word_problems": 3.2,
                    "algebra": 2.8,
                    "geometry": 2.5
                }.get(domain, 3.0)
        
        if not models:
            print("❌ No trained models found! Train domain models first.")
            return None
        
        print(f"📋 Found {len(models)} trained models: {list(models.keys())}")
        
        # Choose merging method
        if method == "performance_weighted":
            weights = self.calculate_domain_weights(domain_losses)
            merged_model = self.progressive_weight_averaging(models, weights)
        
        elif method == "adaptive_layer":
            merged_model = self.adaptive_layer_merging(models)
        
        elif method == "equal_weighted":
            equal_weights = {domain: 1.0/len(models) for domain in models.keys()}
            merged_model = self.progressive_weight_averaging(models, equal_weights)
        
        else:
            raise ValueError(f"Unknown merging method: {method}")
        
        # Save merged model
        merged_path = "/fast/checkpoints/pwa_merged_math_model.pt"
        torch.save(merged_model, merged_path)
        print(f"\n💾 Merged model saved to: {merged_path}")
        
        # Create summary
        summary = {
            "method": method,
            "domains_merged": list(models.keys()),
            "domain_losses": domain_losses,
            "expected_performance": "Better generalization across all math domains",
            "specialized_strengths": {
                "arithmetic": "Precise calculations",
                "word_problems": "Multi-step reasoning", 
                "algebra": "Symbolic manipulation",
                "geometry": "Spatial concepts"
            }
        }
        
        with open("/fast/checkpoints/pwa_merge_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        return merged_model

def main():
    """Main PWA merging workflow"""
    
    install_dependencies()
    
    # Initialize PWA merger
    merger = PWAMathMerger()
    
    # Try different merging strategies
    strategies = ["performance_weighted", "adaptive_layer", "equal_weighted"]
    
    for strategy in strategies:
        print(f"\n{'='*70}")
        print(f"🧮 Testing PWA Strategy: {strategy.replace('_', ' ').title()}")
        print(f"{'='*70}")
        
        merged_model = merger.merge_models(method=strategy)
        
        if merged_model:
            # Save strategy-specific checkpoint
            strategy_path = f"/fast/checkpoints/pwa_merged_{strategy}.pt"
            torch.save(merged_model, strategy_path)
            print(f"✅ {strategy} model saved to: {strategy_path}")
        
        print("\n" + "🔥" * 70)
    
    print("\n🎯 PWA Merging Complete!")
    print("\n🚀 Next Steps:")
    print("1. Copy merged checkpoint to web deployment")
    print("2. Restart web service to load PWA model")
    print("3. Test on comprehensive math problems")
    print("4. Compare performance across domains")
    
    print("\n✨ Expected Benefits:")
    print("• Preserved domain expertise")
    print("• Reduced catastrophic forgetting")
    print("• Better generalization")
    print("• Improved robustness across math types")

if __name__ == "__main__":
    main()