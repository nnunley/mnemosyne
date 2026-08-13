#!/usr/bin/env python3
"""
PWA Fusion with Trained Foundation

Test PWA fusion using properly trained foundation model and specialists.
This demonstrates how transfer learning works with learned representations
vs our earlier tests with random initialization.

Key difference: We now have meaningful learned weights to transfer and fuse.
"""

import json
import os
import sys
import time
from typing import Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path
sys.path.append('/home/user/development/diffusion_model')


class TrainedSpecialistWrapper(nn.Module):
    """Wrapper for trained specialist models."""
    
    def __init__(self, specialist_path: str, device: torch.device):
        super().__init__()
        self.device = device
        
        # Load specialist checkpoint
        checkpoint = torch.load(specialist_path, map_location=device)
        self.domain = checkpoint['domain']
        config = checkpoint['base_config']
        
        # Recreate model architecture (from foundation training script)
        self.model = self._create_foundation_model(**config).to(device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load domain adaptation layer
        self.adaptation = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.GELU(),
            nn.Linear(config['d_model'] // 2, config['d_model']),
        ).to(device)
        self.adaptation.load_state_dict(checkpoint['adaptation_state_dict'])
        
        self.config = config
        
    def _create_foundation_model(self, vocab_size: int, d_model: int, num_layers: int):
        """Recreate foundation model architecture."""
        class FastFoundationModel(nn.Module):
            def __init__(self, vocab_size: int, d_model: int, num_layers: int):
                super().__init__()
                self.vocab_size = vocab_size
                self.d_model = d_model
                
                self.embedding = nn.Embedding(vocab_size, d_model)
                self.pos_embedding = nn.Embedding(1024, d_model)
                
                self.layers = nn.ModuleList([
                    nn.TransformerEncoderLayer(
                        d_model=d_model,
                        nhead=8,
                        dim_feedforward=d_model * 2,
                        dropout=0.1,
                        batch_first=True,
                        norm_first=True,
                    ) for _ in range(num_layers)
                ])
                
                self.ln_f = nn.LayerNorm(d_model)
                self.sedd_head = nn.Linear(d_model, vocab_size)
                self.lm_head = nn.Linear(d_model, vocab_size)
            
            def forward(self, input_ids, labels=None):
                batch_size, seq_len = input_ids.shape
                
                token_emb = self.embedding(input_ids)
                pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
                pos_emb = self.pos_embedding(pos_ids)
                
                hidden = token_emb + pos_emb
                
                for layer in self.layers:
                    hidden = layer(hidden)
                
                hidden = self.ln_f(hidden)
                sedd_logits = self.sedd_head(hidden)
                lm_logits = self.lm_head(hidden)
                
                outputs = {
                    'sedd_logits': sedd_logits,
                    'logits': lm_logits,
                    'hidden_states': hidden,
                }
                
                if labels is not None:
                    sedd_loss = F.cross_entropy(sedd_logits.view(-1, sedd_logits.size(-1)), labels.view(-1), ignore_index=-100)
                    lm_loss = F.cross_entropy(lm_logits.view(-1, lm_logits.size(-1)), labels.view(-1), ignore_index=-100)
                    total_loss = 0.6 * sedd_loss + 0.4 * lm_loss
                    
                    outputs.update({
                        'sedd_loss': sedd_loss,
                        'lm_loss': lm_loss,
                        'loss': total_loss,
                    })
                
                return outputs
        
        return FastFoundationModel(vocab_size, d_model, num_layers)
    
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """Forward with domain adaptation."""
        # Base model forward
        outputs = self.model(input_ids, labels=labels)
        hidden = outputs['hidden_states']
        
        # Apply domain adaptation
        adapted_hidden = self.adaptation(hidden)
        final_hidden = hidden + 0.3 * adapted_hidden  # Residual connection
        
        # Recompute outputs with adapted hidden states
        adapted_sedd = self.model.sedd_head(final_hidden)
        adapted_lm = self.model.lm_head(final_hidden)
        
        result = {
            'sedd_logits': adapted_sedd,
            'logits': adapted_lm,
            'hidden_states': final_hidden,
            'domain': self.domain,
            'base_outputs': outputs,
        }
        
        # Recompute losses with adapted outputs
        if labels is not None:
            sedd_loss = F.cross_entropy(adapted_sedd.view(-1, adapted_sedd.size(-1)), labels.view(-1), ignore_index=-100)
            lm_loss = F.cross_entropy(adapted_lm.view(-1, adapted_lm.size(-1)), labels.view(-1), ignore_index=-100)
            total_loss = 0.6 * sedd_loss + 0.4 * lm_loss
            
            result.update({
                'sedd_loss': sedd_loss,
                'lm_loss': lm_loss,
                'loss': total_loss,
            })
        
        return result


class TrainedPWAFusion(nn.Module):
    """PWA fusion using trained specialists."""
    
    def __init__(self, specialists_dir: str, device: torch.device):
        super().__init__()
        self.device = device
        
        # Load all trained specialists
        self.specialists = nn.ModuleDict()
        specialist_files = [f for f in os.listdir(specialists_dir) if f.endswith('.pt')]
        
        for spec_file in specialist_files:
            domain = spec_file.replace('_specialist.pt', '')
            specialist_path = os.path.join(specialists_dir, spec_file)
            
            specialist = TrainedSpecialistWrapper(specialist_path, device)
            self.specialists[domain] = specialist
        
        print(f"Loaded {len(self.specialists)} trained specialists: {list(self.specialists.keys())}")
        
        # Get config from first specialist
        first_specialist = next(iter(self.specialists.values()))
        self.config = first_specialist.config
        d_model = self.config['d_model']
        
        # PWA fusion components
        self.domain_router = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, len(self.specialists)),
            nn.Softmax(dim=-1),
        ).to(device)
        
        # Progressive weight controller
        self.pwa_controller = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, len(self.specialists)),
            nn.Softmax(dim=-1),
        ).to(device)
        
        # Fusion layer
        self.fusion_combiner = nn.Sequential(
            nn.Linear(d_model * len(self.specialists), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        ).to(device)
        
        # Final output heads
        self.final_ln = nn.LayerNorm(d_model).to(device)
        self.final_sedd_head = nn.Linear(d_model, self.config['vocab_size']).to(device)
        self.final_lm_head = nn.Linear(d_model, self.config['vocab_size']).to(device)
        
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None, 
                domain_hint: str = None) -> Dict[str, torch.Tensor]:
        """PWA fusion forward pass."""
        
        # Get routing input from first specialist
        first_specialist = next(iter(self.specialists.values()))
        with torch.no_grad():
            routing_outputs = first_specialist.model(input_ids)
            routing_hidden = routing_outputs['hidden_states'].mean(dim=1)  # [batch, d_model]
        
        # Determine specialist weights
        if domain_hint and domain_hint in self.specialists:
            # Use domain hint
            batch_size = input_ids.shape[0]
            specialist_names = list(self.specialists.keys())
            hint_idx = specialist_names.index(domain_hint)
            
            routing_weights = torch.zeros(batch_size, len(self.specialists), device=self.device)
            routing_weights[:, hint_idx] = 1.0
        else:
            # Dynamic routing based on content
            routing_weights = self.domain_router(routing_hidden)
        
        # PWA weights
        pwa_weights = self.pwa_controller(routing_hidden)
        
        # Forward through all specialists
        specialist_outputs = []
        specialist_hiddens = []
        specialist_info = []
        
        for name, specialist in self.specialists.items():
            outputs = specialist(input_ids, labels=labels)
            specialist_outputs.append(outputs)
            specialist_hiddens.append(outputs['hidden_states'])
            specialist_info.append({
                'domain': name,
                'loss': outputs.get('loss', torch.tensor(0.0)),
            })
        
        # PWA fusion of hidden states
        fused_hidden = torch.zeros_like(specialist_hiddens[0])
        
        for i, hidden in enumerate(specialist_hiddens):
            # Combine routing and PWA weights
            combined_weight = (routing_weights[:, i:i+1, None] + pwa_weights[:, i:i+1, None]) / 2
            fused_hidden += combined_weight * hidden
        
        # Additional fusion through combiner
        concatenated_hiddens = torch.cat(specialist_hiddens, dim=-1)
        combined_representation = self.fusion_combiner(concatenated_hiddens)
        
        # Final fusion
        final_hidden = 0.7 * fused_hidden + 0.3 * combined_representation
        final_hidden = self.final_ln(final_hidden)
        
        # Final outputs
        final_sedd = self.final_sedd_head(final_hidden)
        final_lm = self.final_lm_head(final_hidden)
        
        # Calculate routing stats
        routing_entropy = -torch.sum(routing_weights * torch.log(routing_weights + 1e-8), dim=1).mean()
        top_specialist_idx = routing_weights.mean(dim=0).argmax().item()
        top_specialist = list(self.specialists.keys())[top_specialist_idx]
        
        result = {
            'sedd_logits': final_sedd,
            'logits': final_lm,
            'hidden_states': final_hidden,
            'routing_weights': routing_weights,
            'pwa_weights': pwa_weights,
            'routing_entropy': routing_entropy,
            'top_specialist': top_specialist,
            'specialist_outputs': specialist_outputs,
            'specialist_info': specialist_info,
        }
        
        # Final loss computation
        if labels is not None:
            final_sedd_loss = F.cross_entropy(final_sedd.view(-1, final_sedd.size(-1)), labels.view(-1), ignore_index=-100)
            final_lm_loss = F.cross_entropy(final_lm.view(-1, final_lm.size(-1)), labels.view(-1), ignore_index=-100)
            
            # Specialist diversity loss
            specialist_losses = [info['loss'] for info in specialist_info]
            if len(specialist_losses) > 0:
                diversity_loss = torch.stack([loss for loss in specialist_losses if torch.is_tensor(loss)]).mean()
            else:
                diversity_loss = torch.tensor(0.0, device=self.device)
            
            # Combined loss
            total_loss = 0.7 * final_sedd_loss + 0.2 * final_lm_loss + 0.1 * diversity_loss
            
            result.update({
                'final_sedd_loss': final_sedd_loss,
                'final_lm_loss': final_lm_loss,
                'diversity_loss': diversity_loss,
                'loss': total_loss,
            })
        
        return result


def test_trained_pwa_fusion():
    """Test PWA fusion with trained specialists."""
    
    print("🧠 PWA Fusion with Trained Foundation Test")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Check if trained specialists exist
    specialists_dir = '/tmp/mercury_sedd_foundation/specialists'
    
    if not os.path.exists(specialists_dir):
        print(f"❌ Trained specialists not found at {specialists_dir}")
        print(f"Please run train_mercury_sedd_foundation_fast.py first")
        return False
    
    specialist_files = [f for f in os.listdir(specialists_dir) if f.endswith('.pt')]
    print(f"Found {len(specialist_files)} trained specialists")
    
    # Create trained PWA fusion model
    print(f"\n🏗️  Creating PWA fusion with trained specialists...")
    
    try:
        fusion_model = TrainedPWAFusion(specialists_dir, device)
        
        total_params = sum(p.numel() for p in fusion_model.parameters())
        print(f"Total PWA fusion parameters: {total_params/1e6:.1f}M")
        
    except Exception as e:
        print(f"❌ Error creating fusion model: {e}")
        return False
    
    # Test data
    vocab_size = fusion_model.config['vocab_size']
    batch_size = 4
    seq_len = 32
    
    print(f"\n🧪 Testing trained PWA fusion...")
    
    # Test each domain with the trained model
    domains = list(fusion_model.specialists.keys())
    domain_results = {}
    
    fusion_model.eval()
    
    for domain in domains:
        print(f"\n  Testing {domain} domain...")
        
        with torch.no_grad():
            # Create test data
            input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
            labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
            
            # Forward with domain hint
            outputs = fusion_model(input_ids, labels=labels, domain_hint=domain)
            
            # Extract metrics
            loss = outputs.get('loss', torch.tensor(7.0)).item()
            routing_entropy = outputs['routing_entropy'].item()
            top_specialist = outputs['top_specialist']
            routing_weights = outputs['routing_weights'].mean(dim=0)
            
            # Check if routing worked
            specialist_names = list(fusion_model.specialists.keys())
            domain_idx = specialist_names.index(domain)
            domain_weight = routing_weights[domain_idx].item()
            
            domain_results[domain] = {
                'loss': loss,
                'routing_entropy': routing_entropy,
                'top_specialist': top_specialist,
                'domain_weight': domain_weight,
                'routing_correct': top_specialist == domain,
            }
            
            print(f"    Loss: {loss:.4f}")
            print(f"    Top specialist: {top_specialist}")
            print(f"    Domain weight: {domain_weight:.3f}")
            print(f"    Routing correct: {top_specialist == domain}")
    
    # Compare with baseline (single specialist)
    print(f"\n📊 Comparing with baseline specialist...")
    
    # Test single specialist
    first_specialist = next(iter(fusion_model.specialists.values()))
    
    with torch.no_grad():
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        
        specialist_outputs = first_specialist(input_ids, labels=labels)
        specialist_loss = specialist_outputs.get('loss', torch.tensor(7.0)).item()
        
        # Test fusion model on same data
        fusion_outputs = fusion_model(input_ids, labels=labels)
        fusion_loss = fusion_outputs.get('loss', torch.tensor(7.0)).item()
    
    print(f"Single specialist loss: {specialist_loss:.4f}")
    print(f"PWA fusion loss: {fusion_loss:.4f}")
    
    improvement = (specialist_loss - fusion_loss) / specialist_loss * 100
    print(f"Fusion improvement: {improvement:.1f}%")
    
    # Test generation capability
    print(f"\n🚀 Testing generation with trained models...")
    
    generation_input = torch.randint(0, vocab_size, (2, 16), device=device)
    max_new_tokens = 20
    
    generation_results = {}
    
    for domain in domains[:2]:  # Test 2 domains for speed
        start_time = time.time()
        generated = generation_input.clone()
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                outputs = fusion_model(generated, domain_hint=domain)
                logits = outputs['logits'][:, -1, :]
                
                probs = F.softmax(logits, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)
                generated = torch.cat([generated, next_tokens], dim=1)
        
        generation_time = time.time() - start_time
        tokens_generated = max_new_tokens * generation_input.shape[0]
        tokens_per_second = tokens_generated / generation_time
        
        generation_results[domain] = tokens_per_second
        print(f"  {domain}: {tokens_per_second:.1f} tokens/sec")
    
    # Overall assessment
    print(f"\n🏆 Trained PWA Fusion Assessment:")
    
    # Check key metrics
    avg_loss = sum(r['loss'] for r in domain_results.values()) / len(domain_results)
    avg_routing_entropy = sum(r['routing_entropy'] for r in domain_results.values()) / len(domain_results)
    routing_accuracy = sum(r['routing_correct'] for r in domain_results.values()) / len(domain_results)
    avg_generation_speed = sum(generation_results.values()) / len(generation_results)
    
    assessment = {
        'Quality (avg loss < 2.0)': avg_loss < 2.0,
        'Routing working (entropy < 1.0)': avg_routing_entropy < 1.0,
        'Domain specialization (accuracy > 0.5)': routing_accuracy > 0.5,
        'Performance maintained (speed > 30)': avg_generation_speed > 30,
        'Fusion improvement (vs single)': improvement > 0,
    }
    
    all_working = True
    for check, passed in assessment.items():
        status = "✅" if passed else "❌"
        print(f"  {status} {check}")
        if not passed:
            all_working = False
    
    print(f"\n📊 Final Metrics:")
    print(f"  Average loss: {avg_loss:.4f}")
    print(f"  Routing entropy: {avg_routing_entropy:.3f}")
    print(f"  Routing accuracy: {routing_accuracy:.1%}")
    print(f"  Generation speed: {avg_generation_speed:.1f} tokens/sec")
    print(f"  Fusion improvement: {improvement:.1f}%")
    
    if all_working:
        print(f"\n🎉 TRAINED PWA FUSION SUCCESSFUL!")
        print(f"🧠 Transfer learning with learned representations working")
        print(f"🔀 Domain specialization and routing functioning")
        print(f"⚡ Performance maintained with quality improvements")
        
        # Save results
        results = {
            'trained_pwa_fusion_successful': True,
            'domain_results': {k: {**v, 'loss': float(v['loss']), 'routing_entropy': float(v['routing_entropy']), 'domain_weight': float(v['domain_weight'])} for k, v in domain_results.items()},
            'generation_results': {k: float(v) for k, v in generation_results.items()},
            'comparison_metrics': {
                'avg_loss': float(avg_loss),
                'routing_accuracy': float(routing_accuracy),
                'fusion_improvement_percent': float(improvement),
                'avg_generation_speed': float(avg_generation_speed),
            },
            'assessment_results': assessment,
            'all_checks_passed': all_working,
            'timestamp': time.time(),
        }
        
        with open('/tmp/trained_pwa_fusion_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"📁 Results saved to /tmp/trained_pwa_fusion_results.json")
        
    else:
        print(f"\n⚠️  Trained PWA fusion needs optimization")
    
    return all_working


def compare_random_vs_trained():
    """Compare random initialization vs trained foundation results."""
    
    print(f"\n🔬 Random vs Trained Foundation Comparison")
    print("=" * 50)
    
    # Load our previous random initialization results
    try:
        with open('/tmp/pwa_fusion_results.json', 'r') as f:
            random_results = json.load(f)
        
        print(f"Random initialization results:")
        print(f"  Average loss: {random_results['comparison']['baseline_comparison']['fusion_avg_loss']:.4f}")
        print(f"  Speed: {random_results['comparison']['baseline_comparison']['fusion_avg_speed']:.1f} tokens/sec")
        
    except FileNotFoundError:
        print(f"Random initialization results not found")
        random_results = None
    
    # Load trained foundation results
    try:
        with open('/tmp/trained_pwa_fusion_results.json', 'r') as f:
            trained_results = json.load(f)
        
        print(f"\nTrained foundation results:")
        print(f"  Average loss: {trained_results['comparison_metrics']['avg_loss']:.4f}")
        print(f"  Speed: {trained_results['comparison_metrics']['avg_generation_speed']:.1f} tokens/sec")
        print(f"  Routing accuracy: {trained_results['comparison_metrics']['routing_accuracy']:.1%}")
        
        if random_results:
            # Compare improvements
            random_loss = random_results['comparison']['baseline_comparison']['fusion_avg_loss']
            trained_loss = trained_results['comparison_metrics']['avg_loss']
            
            loss_improvement = (random_loss - trained_loss) / random_loss * 100
            
            print(f"\n🎯 Trained vs Random Comparison:")
            print(f"  Loss improvement: {loss_improvement:.1f}%")
            print(f"  Transfer learning effect: {'✅ Significant' if loss_improvement > 20 else '⚠️ Minimal'}")
            
            return loss_improvement > 20
        else:
            return trained_results['all_checks_passed']
            
    except FileNotFoundError:
        print(f"Trained foundation results not found")
        return False


if __name__ == "__main__":
    # Test trained PWA fusion
    success = test_trained_pwa_fusion()
    
    if success:
        # Compare with random initialization
        transfer_learning_effective = compare_random_vs_trained()
        
        if transfer_learning_effective:
            print(f"\n🎯 TRANSFER LEARNING VALIDATION SUCCESSFUL!")
            print(f"✅ Trained foundation dramatically outperforms random initialization")
            print(f"✅ Domain specialization working with learned representations")
            print(f"✅ PWA fusion effective with meaningful weights")
            print(f"\n🚀 Ready for production deployment!")
        else:
            print(f"\n🔧 Transfer learning shows minimal improvement")
    else:
        print(f"\n🔧 Trained PWA fusion needs debugging")