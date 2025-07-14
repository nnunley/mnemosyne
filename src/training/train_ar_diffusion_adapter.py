"""
Training script for AR to Diffusion adapter.
Demonstrates how to adapt Qwen-2.5-Coder to a diffusion model.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import logging
from typing import Optional, Dict, Any
import wandb
from tqdm import tqdm
import os

from ..models.ar_to_diffusion_adapter import adapt_ar_model_to_diffusion
from ..models.mnemosyne_memory import MnemosyneMemoryModule
from ..data.code_dataset import CodeDataset

logger = logging.getLogger(__name__)


class ARDiffusionTrainer:
    """Trainer for AR to Diffusion adapted models."""
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-1.5B",
        learning_rate: float = 1e-4,
        batch_size: int = 8,
        gradient_accumulation_steps: int = 4,
        num_epochs: int = 3,
        warmup_steps: int = 1000,
        anneal_steps: int = 10000,
        diffusion_steps: int = 1000,
        max_seq_length: int = 512,
        device: str = "cuda",
        output_dir: str = "./outputs",
        use_memory: bool = True,
        memory_size: int = 128,
        log_wandb: bool = True
    ):
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_epochs = num_epochs
        self.warmup_steps = warmup_steps
        self.anneal_steps = anneal_steps
        self.diffusion_steps = diffusion_steps
        self.max_seq_length = max_seq_length
        self.device = device
        self.output_dir = output_dir
        self.use_memory = use_memory
        self.memory_size = memory_size
        self.log_wandb = log_wandb
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize memory module if requested
        self.memory_module = None
        if use_memory:
            # Get model config for hidden size
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name)
            hidden_size = config.hidden_size
            
            self.memory_module = MnemosyneMemoryModule(
                hidden_size=hidden_size,
                memory_size=memory_size,
                num_heads=8,
                dropout=0.1
            ).to(device)
        
        # Initialize model adapter
        self.model = adapt_ar_model_to_diffusion(
            model_name_or_path=model_name,
            tokenizer=self.tokenizer,
            device=device,
            anneal_steps=anneal_steps,
            enable_shift=True,
            memory_module=self.memory_module
        )
        
        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01
        )
        
        # Initialize wandb if requested
        if log_wandb:
            wandb.init(
                project="ar-to-diffusion-adapter",
                name=f"{model_name.split('/')[-1]}-diffusion",
                config={
                    "model_name": model_name,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "gradient_accumulation_steps": gradient_accumulation_steps,
                    "num_epochs": num_epochs,
                    "warmup_steps": warmup_steps,
                    "anneal_steps": anneal_steps,
                    "diffusion_steps": diffusion_steps,
                    "max_seq_length": max_seq_length,
                    "use_memory": use_memory,
                    "memory_size": memory_size
                }
            )
    
    def train(self, train_dataloader: DataLoader, val_dataloader: Optional[DataLoader] = None):
        """Main training loop."""
        # Calculate total training steps
        num_training_steps = len(train_dataloader) * self.num_epochs // self.gradient_accumulation_steps
        
        # Initialize scheduler
        scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=num_training_steps
        )
        
        # Training loop
        global_step = 0
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            logger.info(f"Starting epoch {epoch + 1}/{self.num_epochs}")
            
            # Training
            self.model.train()
            epoch_loss = 0
            epoch_steps = 0
            
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}")
            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch.get('attention_mask', None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                
                # Sample timestep
                t = torch.rand(input_ids.size(0), device=self.device)
                
                # Forward pass
                outputs = self.model.diffusion_forward(
                    x_0=input_ids,
                    t=t,
                    attention_mask=None,  # Let model handle attention mask annealing
                    src_mask=None
                )
                
                loss = outputs['loss'] / self.gradient_accumulation_steps
                loss.backward()
                
                # Update weights
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    scheduler.step()
                    self.optimizer.zero_grad()
                    
                    # Update attention mask annealer
                    self.model.mask_annealer.step()
                    
                    global_step += 1
                    
                    # Log metrics
                    if self.log_wandb and global_step % 10 == 0:
                        wandb.log({
                            'train/loss': outputs['loss'].item(),
                            'train/unweighted_loss': outputs['unweighted_loss'].item(),
                            'train/learning_rate': scheduler.get_last_lr()[0],
                            'train/attention_anneal_ratio': min(1.0, global_step / self.anneal_steps),
                            'train/global_step': global_step
                        })
                
                epoch_loss += outputs['loss'].item()
                epoch_steps += 1
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': outputs['loss'].item(),
                    'anneal': f"{min(1.0, global_step / self.anneal_steps):.3f}"
                })
            
            # Validation
            if val_dataloader is not None:
                val_loss = self.validate(val_dataloader)
                logger.info(f"Epoch {epoch + 1} - Validation loss: {val_loss:.4f}")
                
                if self.log_wandb:
                    wandb.log({
                        'val/loss': val_loss,
                        'val/epoch': epoch + 1
                    })
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint(f"best_model_epoch_{epoch + 1}")
            
            # Save checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}")
            
            logger.info(f"Epoch {epoch + 1} completed. Average loss: {epoch_loss / epoch_steps:.4f}")
    
    def validate(self, val_dataloader: DataLoader) -> float:
        """Validation loop."""
        self.model.eval()
        total_loss = 0
        total_steps = 0
        
        with torch.no_grad():
            for batch in tqdm(val_dataloader, desc="Validation"):
                input_ids = batch['input_ids'].to(self.device)
                
                # Sample multiple timesteps for better estimation
                val_losses = []
                for _ in range(5):
                    t = torch.rand(input_ids.size(0), device=self.device)
                    outputs = self.model.diffusion_forward(
                        x_0=input_ids,
                        t=t,
                        attention_mask=None,
                        src_mask=None
                    )
                    val_losses.append(outputs['loss'].item())
                
                total_loss += sum(val_losses) / len(val_losses)
                total_steps += 1
        
        return total_loss / total_steps
    
    def generate_samples(self, prompts: list[str], max_new_tokens: int = 100) -> list[str]:
        """Generate samples from the model."""
        self.model.eval()
        generated_texts = []
        
        with torch.no_grad():
            for prompt in prompts:
                # Tokenize prompt
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_seq_length
                ).to(self.device)
                
                # Generate
                output_ids = self.model.generate(
                    input_ids=inputs['input_ids'],
                    max_new_tokens=max_new_tokens,
                    diffusion_steps=self.diffusion_steps,
                    temperature=0.8,
                    top_p=0.9,
                    src_mask=torch.ones_like(inputs['input_ids'], dtype=torch.bool)
                )
                
                # Decode
                generated_text = self.tokenizer.decode(
                    output_ids[0],
                    skip_special_tokens=True
                )
                generated_texts.append(generated_text)
        
        return generated_texts
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint_dir = os.path.join(self.output_dir, name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save model
        torch.save(self.model.state_dict(), os.path.join(checkpoint_dir, "model.pt"))
        
        # Save tokenizer
        self.tokenizer.save_pretrained(checkpoint_dir)
        
        # Save config
        config = {
            "model_name": self.model_name,
            "anneal_steps": self.anneal_steps,
            "diffusion_steps": self.diffusion_steps,
            "use_memory": self.use_memory,
            "memory_size": self.memory_size
        }
        
        import json
        with open(os.path.join(checkpoint_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Checkpoint saved to {checkpoint_dir}")


def main():
    """Example usage of the trainer."""
    # Initialize trainer
    trainer = ARDiffusionTrainer(
        model_name="Qwen/Qwen2.5-Coder-1.5B",  # Can also use "gpt2", "facebook/opt-1.3b", etc.
        learning_rate=1e-4,
        batch_size=8,
        gradient_accumulation_steps=4,
        num_epochs=3,
        warmup_steps=1000,
        anneal_steps=10000,
        diffusion_steps=100,
        max_seq_length=512,
        use_memory=True,
        memory_size=128
    )
    
    # Create dummy dataloaders for demonstration
    # In practice, use CodeDataset or your own dataset
    from ..data.dummy_dataset import create_dummy_dataloader
    train_dataloader = create_dummy_dataloader(
        tokenizer=trainer.tokenizer,
        num_samples=1000,
        max_length=512,
        batch_size=8
    )
    val_dataloader = create_dummy_dataloader(
        tokenizer=trainer.tokenizer,
        num_samples=100,
        max_length=512,
        batch_size=8
    )
    
    # Train
    trainer.train(train_dataloader, val_dataloader)
    
    # Generate samples
    prompts = [
        "def fibonacci(n):",
        "class NeuralNetwork(nn.Module):",
        "# Function to sort a list using quicksort"
    ]
    
    generated = trainer.generate_samples(prompts, max_new_tokens=100)
    for prompt, output in zip(prompts, generated):
        print(f"\nPrompt: {prompt}")
        print(f"Generated: {output}")


if __name__ == "__main__":
    main()