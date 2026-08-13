#!/usr/bin/env python3
"""
HRM-Enhanced SEDD Training Script
Following HRM paper's training methodology with checkpoint management
"""

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import time
import os
import sys
from typing import Dict, List, Any
import json
import mlflow
import mlflow.pytorch

# Add project root to path
sys.path.append('/workspace')
from models.hrm_enhanced_sedd import HRMEnhancedSEDD

class MathDataset(Dataset):
    """Simple math dataset for HRM training (1000 examples as per HRM paper)"""
    
    def __init__(self, size: int = 1000):
        self.size = size
        self.examples = self._generate_examples()
    
    def _generate_examples(self) -> List[Dict[str, str]]:
        """Generate 1000 math examples following HRM's data efficiency approach"""
        examples = []
        
        # Arithmetic (250 examples)
        for i in range(250):
            a, b = torch.randint(1, 100, (2,)).tolist()
            op = ['+', '-', '*'][i % 3]
            if op == '+':
                result = a + b
            elif op == '-':
                result = a - b
            else:  # multiplication
                result = a * b
            
            examples.append({
                'problem': f"What is {a} {op} {b}?",
                'solution': f"The answer is {result}."
            })
        
        # Word problems (250 examples)
        templates = [
            ("A train travels {speed} miles in {time} hours. What is its speed?", 
             lambda s, t: f"The speed is {s//t} miles per hour."),
            ("If {items} items cost ${cost}, how much does one item cost?", 
             lambda i, c: f"One item costs ${c//i}."),
            ("A rectangle has length {l} and width {w}. What is its area?", 
             lambda l, w: f"The area is {l*w} square units.")
        ]
        
        for i in range(250):
            template, solver = templates[i % len(templates)]
            a, b = torch.randint(2, 20, (2,)).tolist()
            problem = template.format(speed=a*b, time=a, items=a, cost=a*b, l=a, w=b)
            solution = solver(a*b, a) if 'speed' in template or 'cost' in template else solver(a, b)
            
            examples.append({
                'problem': problem,
                'solution': solution
            })
        
        # Algebra (250 examples)
        for i in range(250):
            x = torch.randint(1, 20, (1,)).item()
            a = torch.randint(2, 10, (1,)).item()
            b = torch.randint(1, 50, (1,)).item()
            result = a * x + b
            
            examples.append({
                'problem': f"Solve for x: {a}x + {b} = {result}",
                'solution': f"x = {x}"
            })
        
        # Geometry (250 examples)
        for i in range(250):
            if i % 2 == 0:
                # Circle area
                r = torch.randint(1, 15, (1,)).item()
                area = 3.14159 * r * r
                examples.append({
                    'problem': f"Find the area of a circle with radius {r}.",
                    'solution': f"The area is approximately {area:.2f} square units."
                })
            else:
                # Triangle area
                b = torch.randint(2, 20, (1,)).item()
                h = torch.randint(2, 20, (1,)).item()
                area = 0.5 * b * h
                examples.append({
                    'problem': f"Find the area of a triangle with base {b} and height {h}.",
                    'solution': f"The area is {area} square units."
                })
        
        return examples
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return self.examples[idx]

class HRMTrainer:
    """
    HRM Training following the paper's methodology:
    - No pre-training required
    - 1000 training examples
    - Early stopping at 98% accuracy
    - Separate checkpoint management
    """
    
    def __init__(self, model: HRMEnhancedSEDD, learning_rate: float = 1e-4):
        self.model = model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # HRM training parameters (following paper)
        self.max_epochs = 100
        self.early_stopping_patience = 5
        self.checkpoint_dir = "/fast/checkpoints/hrm"
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Separate optimizers for H and L modules (HRM approach)
        self.h_optimizer = optim.Adam(self.model.h_module.parameters(), lr=learning_rate * 0.5)  # Slower for planning
        self.l_optimizer = optim.Adam(self.model.l_module.parameters(), lr=learning_rate)       # Normal for execution
        self.diffusion_optimizer = optim.Adam(self.model.diffusion_head.parameters(), lr=learning_rate * 1.5)  # Faster for output
        self.convergence_optimizer = optim.Adam(self.model.convergence_manager.parameters(), lr=learning_rate * 0.8)
        
        # Track training progress
        self.train_history = []
        self.best_accuracy = 0.0
        self.patience_counter = 0
        
        print(f"🎯 HRM Trainer initialized")
        print(f"📊 Device: {self.device}")
        print(f"🔧 Learning rates: H={learning_rate*0.5:.1e}, L={learning_rate:.1e}, Diffusion={learning_rate*1.5:.1e}")
    
    def compute_loss(self, batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        """Compute loss for a batch following HRM methodology"""
        batch_size = len(batch)
        total_loss = 0.0
        correct_predictions = 0
        
        for example in batch:
            # Tokenize problem and solution
            problem_text = example['problem'] + " " + example['solution']
            
            tokens = self.model.tokenizer(
                problem_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            ).to(self.device)
            
            input_ids = tokens['input_ids']
            
            # Forward pass with HRM
            outputs = self.model(input_ids[:, :-1], labels=input_ids[:, 1:])
            
            # Calculate loss
            if outputs['loss'] is not None:
                total_loss += outputs['loss']
                
                # Check accuracy (simplified)
                with torch.no_grad():
                    predictions = torch.argmax(outputs['logits'], dim=-1)
                    target = input_ids[:, 1:]
                    correct = (predictions == target).float().mean()
                    if correct > 0.8:  # Consider "correct" if 80% of tokens match
                        correct_predictions += 1
        
        avg_loss = total_loss / batch_size
        accuracy = correct_predictions / batch_size
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'hierarchical_stats': {
                'avg_h_steps': outputs.get('reasoning_result', {}).get('total_h_steps', 0),
                'avg_l_steps': outputs.get('reasoning_result', {}).get('total_l_steps', 0),
                'convergence_rate': outputs.get('reasoning_result', {}).get('convergence_achieved', False)
            }
        }
    
    def train_step(self, batch: List[Dict[str, str]]) -> Dict[str, Any]:
        """Single training step with HRM-style separate optimization"""
        
        # Zero gradients for all optimizers
        self.h_optimizer.zero_grad()
        self.l_optimizer.zero_grad()
        self.diffusion_optimizer.zero_grad()
        self.convergence_optimizer.zero_grad()
        
        # Forward pass and compute loss
        loss_info = self.compute_loss(batch)
        loss = loss_info['loss']
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping (important for HRM stability)
        torch.nn.utils.clip_grad_norm_(self.model.h_module.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.model.l_module.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.model.convergence_manager.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.model.diffusion_head.parameters(), max_norm=1.0)
        
        # Update parameters
        self.h_optimizer.step()
        self.l_optimizer.step()
        self.diffusion_optimizer.step()
        self.convergence_optimizer.step()
        
        return loss_info
    
    def evaluate(self, dataset: MathDataset, num_samples: int = 100) -> Dict[str, float]:
        """Evaluate model on test samples"""
        self.model.eval()
        
        total_correct = 0
        total_samples = min(num_samples, len(dataset))
        
        with torch.no_grad():
            for i in range(total_samples):
                example = dataset[i]
                try:
                    # Generate response
                    generated, stats = self.model.generate_with_hrm(
                        prompt=example['problem'],
                        max_length=50,
                        temperature=0.1,
                        show_reasoning=False
                    )
                    
                    # Simple correctness check (contains key numbers/words)
                    solution = example['solution'].lower()
                    generated_lower = generated.lower()
                    
                    # Extract expected answer
                    import re
                    numbers_in_solution = re.findall(r'-?\d+\.?\d*', solution)
                    
                    if numbers_in_solution:
                        expected_num = numbers_in_solution[-1]  # Usually the last number is the answer
                        if expected_num in generated_lower:
                            total_correct += 1
                    
                except Exception as e:
                    print(f"⚠️ Evaluation error: {e}")
                    continue
        
        accuracy = total_correct / total_samples
        
        self.model.train()
        return {
            'accuracy': accuracy,
            'correct': total_correct,
            'total': total_samples
        }
    
    def train(self, train_dataset: MathDataset, val_dataset: MathDataset, batch_size: int = 4):
        """
        Train HRM model following paper's methodology
        """
        print(f"🚀 Starting HRM training")
        print(f"📊 Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
        print(f"🎯 Target: 98% accuracy for early stopping")
        
        # Setup MLflow tracking
        mlflow.set_experiment("HRM-Enhanced-SEDD")
        
        with mlflow.start_run():
            # Log hyperparameters
            mlflow.log_params({
                'model_type': 'HRM-Enhanced-SEDD',
                'train_size': len(train_dataset),
                'batch_size': batch_size,
                'max_epochs': self.max_epochs,
                'early_stopping_threshold': self.model.early_stopping_threshold,
                'separate_module_init': True
            })
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            
            for epoch in range(self.max_epochs):
                epoch_start = time.time()
                
                # Training
                self.model.train()
                epoch_loss = 0.0
                epoch_accuracy = 0.0
                total_h_steps = 0
                total_l_steps = 0
                num_batches = 0
                
                for batch_idx, batch in enumerate(train_loader):
                    step_info = self.train_step(batch)
                    
                    epoch_loss += step_info['loss'].item()
                    epoch_accuracy += step_info['accuracy']
                    total_h_steps += step_info['hierarchical_stats']['avg_h_steps']
                    total_l_steps += step_info['hierarchical_stats']['avg_l_steps']
                    num_batches += 1
                    
                    if batch_idx % 10 == 0:
                        print(f"Epoch {epoch+1}, Batch {batch_idx}: Loss={step_info['loss']:.4f}, Acc={step_info['accuracy']:.3f}")
                
                # Calculate epoch averages
                avg_loss = epoch_loss / num_batches
                avg_accuracy = epoch_accuracy / num_batches
                avg_h_steps = total_h_steps / num_batches
                avg_l_steps = total_l_steps / num_batches
                
                # Validation
                val_results = self.evaluate(val_dataset)
                val_accuracy = val_results['accuracy']
                
                epoch_time = time.time() - epoch_start
                
                # Log metrics
                mlflow.log_metrics({
                    'train_loss': avg_loss,
                    'train_accuracy': avg_accuracy,
                    'val_accuracy': val_accuracy,
                    'avg_h_steps_per_sample': avg_h_steps,
                    'avg_l_steps_per_sample': avg_l_steps,
                    'epoch_time': epoch_time
                }, step=epoch)
                
                print(f"📊 Epoch {epoch+1}/{self.max_epochs}")
                print(f"   Train Loss: {avg_loss:.4f}, Train Acc: {avg_accuracy:.3f}")
                print(f"   Val Acc: {val_accuracy:.3f}")
                print(f"   H-steps: {avg_h_steps:.1f}, L-steps: {avg_l_steps:.1f}")
                print(f"   Time: {epoch_time:.1f}s")
                
                # Save checkpoint
                checkpoint_path = f"{self.checkpoint_dir}/hrm_epoch_{epoch+1}.pt"
                self.model.save_hrm_checkpoint(checkpoint_path, epoch+1, val_accuracy)
                
                # Check for early stopping (HRM paper's recommendation)
                if self.model.should_early_stop(val_accuracy):
                    print(f"🛑 Early stopping at epoch {epoch+1}")
                    print(f"🎯 Final validation accuracy: {val_accuracy:.3f}")
                    break
                
                # Track best model
                if val_accuracy > self.best_accuracy:
                    self.best_accuracy = val_accuracy
                    best_checkpoint_path = f"{self.checkpoint_dir}/hrm_best.pt"
                    self.model.save_hrm_checkpoint(best_checkpoint_path, epoch+1, val_accuracy)
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                # Early stopping due to no improvement
                if self.patience_counter >= self.early_stopping_patience:
                    print(f"🛑 Early stopping due to no improvement for {self.early_stopping_patience} epochs")
                    break
            
            print(f"✅ Training completed!")
            print(f"🏆 Best validation accuracy: {self.best_accuracy:.3f}")
            
            # Final evaluation with reasoning analysis
            print(f"\n🧮 Final evaluation with reasoning analysis...")
            final_results = self.evaluate(val_dataset, num_samples=50)
            
            mlflow.log_metrics({
                'final_val_accuracy': final_results['accuracy'],
                'best_val_accuracy': self.best_accuracy
            })
            
            return {
                'best_accuracy': self.best_accuracy,
                'final_accuracy': final_results['accuracy'],
                'total_epochs': epoch + 1
            }

def main():
    """Main training function"""
    print("🧠 HRM-Enhanced SEDD Training")
    print("📋 Following HRM paper methodology:")
    print("   - 1000 training examples")
    print("   - Separate H/L module optimization")
    print("   - Early stopping at 98% accuracy")
    print("   - No pre-training required")
    
    # Create datasets (1000 examples as per HRM paper)
    print("\n📚 Creating datasets...")
    train_dataset = MathDataset(size=800)  # 80% for training
    val_dataset = MathDataset(size=200)    # 20% for validation
    
    # Initialize model with HRM approach
    print("\n🏗️ Initializing HRM-Enhanced model...")
    model = HRMEnhancedSEDD(separate_module_init=True)
    
    # Initialize trainer
    trainer = HRMTrainer(model, learning_rate=1e-4)
    
    # Start training
    print("\n🚀 Starting training...")
    results = trainer.train(train_dataset, val_dataset, batch_size=4)
    
    print(f"\n🎉 Training Results:")
    print(f"   Best Accuracy: {results['best_accuracy']:.3f}")
    print(f"   Final Accuracy: {results['final_accuracy']:.3f}")
    print(f"   Total Epochs: {results['total_epochs']}")
    
    # Test generation capability
    print(f"\n🧮 Testing generation capability...")
    test_prompts = [
        "What is 15 + 27?",
        "Solve for x: 3x + 7 = 22",
        "Find the area of a circle with radius 5."
    ]
    
    for prompt in test_prompts:
        try:
            generated, stats = model.generate_with_hrm(
                prompt=prompt,
                max_length=30,
                temperature=0.1,
                show_reasoning=True
            )
            
            print(f"\n🔍 Prompt: {prompt}")
            print(f"💭 Generated: {generated}")
            print(f"🧠 H-steps: {stats['total_hierarchical_steps']}")
            print(f"🎯 Convergence: {stats['convergence_rate']:.2%}")
            
        except Exception as e:
            print(f"❌ Generation error: {e}")

if __name__ == "__main__":
    main()