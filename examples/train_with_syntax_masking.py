"""
Example training script demonstrating syntax-aware masking with tree-sitter.
Shows integration of DiffuCoder concepts with our Mercury-SEDD implementation.
"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.models.diffusion import AbsorbTransition, UniformTransition
from src.models.losses import CoupledScoreEntropyLoss
from src.models.mercury import MercuryModel
from src.models.syntax_aware_masking import CodeAwareMasking
from src.training.monitoring import TrainingMonitor


class CodeDataset(Dataset):
    """Dataset with syntax-aware masking for code."""

    def __init__(self, data_path, tokenizer, mask_config):
        self.tokenizer = tokenizer
        self.masker = CodeAwareMasking(tokenizer)
        self.mask_config = mask_config

        # Load code samples
        self.samples = self._load_samples(data_path)

    def _load_samples(self, data_path):
        """Load code samples from jsonl file."""
        samples = []
        with open(data_path, "r") as f:
            for line in f:
                data = json.loads(line)
                samples.append({"code": data["code"], "language": data.get("language", "python")})
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Tokenize
        tokens = self.tokenizer.encode(sample["code"])
        tokens = torch.tensor(tokens)

        # Apply syntax-aware masking
        masked_tokens, mask_info = self.masker.mask_batch(
            tokens.unsqueeze(0),
            strategy=self.mask_config.get("strategy", "mixed"),
            mask_ratio=self.mask_config.get("ratio", 0.15),
            language=sample["language"],
        )

        return {
            "input_ids": masked_tokens.squeeze(0),
            "labels": tokens,
            "mask_info": mask_info,
            "language": sample["language"],
        }


def train_with_syntax_masking(config):
    """Training loop with syntax-aware masking."""

    # Initialize tokenizer (example with HuggingFace tokenizer)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)

    # Create dataset with syntax-aware masking
    mask_config = {
        "strategy": config.mask_strategy,  # 'syntax_aware', 'mixed', etc.
        "ratio": config.mask_ratio,
        "preserve_structure": True,
    }

    train_dataset = CodeDataset(config.train_data_path, tokenizer, mask_config)

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4
    )

    # Initialize model
    model = MercuryModel(config)

    # Initialize loss with coupled sampling (DiffuCoder style)
    if config.schedule_type == "uniform":
        transition = UniformTransition(config.vocab_size)
    else:
        transition = AbsorbTransition(config.vocab_size, tokenizer.mask_token_id)

    criterion = CoupledScoreEntropyLoss(transition, coupling_ratio=0.5)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.01)

    # Monitoring
    monitor = TrainingMonitor(experiment_name=config.experiment_name)

    # Log model architecture
    sample_input = torch.randint(0, config.vocab_size, (1, config.max_seq_len))
    monitor.log_model_graph(model, (sample_input, torch.tensor([0.5])))

    # Training loop
    model.train()
    global_step = 0

    for epoch in range(config.num_epochs):
        epoch_metrics = {"total_loss": 0, "syntax_preserved": 0, "mask_coverage": 0}

        for batch_idx, batch in enumerate(train_loader):
            # Move to device
            input_ids = batch["input_ids"].to(config.device)
            labels = batch["labels"].to(config.device)

            # Sample timestep
            batch_size = input_ids.shape[0]
            t = torch.rand(batch_size, device=config.device)

            # Forward pass
            log_ratios = model(input_ids, t)

            # Compute loss with coupled sampling
            loss = criterion(log_ratios, input_ids, labels, t)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

            optimizer.step()

            # Metrics
            epoch_metrics["total_loss"] += loss.item()

            # Log batch metrics
            if batch_idx % config.log_interval == 0:
                batch_metrics = {
                    "loss": loss.item(),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "grad_norm": get_grad_norm(model),
                }

                # Add syntax-specific metrics
                for info in batch["mask_info"]:
                    batch_metrics["mask_ratio_actual"] = info["mask_ratio_actual"]
                    batch_metrics["num_masked_spans"] = len(info["masked_spans"])

                monitor.log_scalars(batch_metrics, global_step)

                # Log example masks periodically
                if batch_idx % (config.log_interval * 10) == 0:
                    log_mask_visualization(
                        monitor,
                        input_ids[0],
                        labels[0],
                        batch["mask_info"][0],
                        tokenizer,
                        global_step,
                    )

                print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")

            global_step += 1

        # Epoch metrics
        avg_loss = epoch_metrics["total_loss"] / len(train_loader)
        print(f"Epoch {epoch} completed. Average loss: {avg_loss:.4f}")

        # Save checkpoint
        if (epoch + 1) % config.save_interval == 0:
            checkpoint_path = Path(config.checkpoint_dir) / f"model_epoch_{epoch+1}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": avg_loss,
                    "config": config,
                },
                checkpoint_path,
            )
            print(f"Checkpoint saved to {checkpoint_path}")


def log_mask_visualization(monitor, masked_ids, original_ids, mask_info, tokenizer, step):
    """Visualize masking patterns in TensorBoard."""
    # Decode tokens
    masked_text = tokenizer.decode(masked_ids.tolist())
    original_text = tokenizer.decode(original_ids.tolist())

    # Create visualization
    vis_text = "### Syntax-Aware Masking Example\\n\\n"
    vis_text += f"**Original Code:**\\n```python\\n{original_text}\\n```\\n\\n"
    vis_text += f"**Masked Code:**\\n```python\\n{masked_text}\\n```\\n\\n"
    vis_text += f"**Mask Statistics:**\\n"
    vis_text += f"- Actual mask ratio: {mask_info['mask_ratio_actual']:.2%}\\n"
    vis_text += f"- Number of masked spans: {len(mask_info['masked_spans'])}\\n"
    vis_text += f"- Preserved structures: {mask_info.get('preserved_structures', 'N/A')}\\n"

    monitor.writer.add_text("masking/examples", vis_text, step)


def get_grad_norm(model):
    """Calculate gradient norm for monitoring."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm**0.5


if __name__ == "__main__":
    # Example configuration
    config = type(
        "Config",
        (),
        {
            "experiment_name": "syntax_aware_diffusion",
            "tokenizer_name": "codeparrot/codeparrot-small",
            "train_data_path": "data/code_samples.jsonl",
            "batch_size": 8,
            "num_epochs": 100,
            "learning_rate": 1e-4,
            "grad_clip": 1.0,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "vocab_size": 32000,
            "max_seq_len": 512,
            "hidden_size": 512,
            "num_heads": 8,
            "num_layers": 8,
            "schedule_type": "absorb",
            "mask_strategy": "mixed",
            "mask_ratio": 0.15,
            "log_interval": 10,
            "save_interval": 5,
            "checkpoint_dir": "checkpoints",
        },
    )()

    # Create checkpoint directory
    Path(config.checkpoint_dir).mkdir(exist_ok=True)

    # Run training
    train_with_syntax_masking(config)
