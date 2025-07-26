"""
Minimal SmolLM → SEDD Brain Transplant
Day 1-2: Load SmolLM2-135M and create basic SEDD wrapper
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class SmolLMSEDD(nn.Module):
    """
    Minimal SEDD wrapper around SmolLM2-135M.

    Strategy:
    1. Load pretrained SmolLM
    2. Freeze all SmolLM weights
    3. Add simple diffusion head
    4. Train only the diffusion head
    """

    def __init__(self, model_name="HuggingFaceTB/SmolLM2-135M", cache_dir="/fast/huggingface"):
        super().__init__()

        print(f"🧠 Loading SmolLM brain: {model_name}")

        # Load pretrained SmolLM (frozen)
        self.smollm = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto", cache_dir=cache_dir
        )

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Freeze SmolLM (brain transplant is frozen initially)
        for param in self.smollm.parameters():
            param.requires_grad = False

        print(f"❄️  Frozen {sum(p.numel() for p in self.smollm.parameters())} SmolLM parameters")

        # Get model dimensions
        self.hidden_size = self.smollm.config.hidden_size
        self.vocab_size = self.smollm.config.vocab_size

        # Add diffusion components (these are trainable)
        self.diffusion_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size * 2),
            nn.GELU(),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.vocab_size),
        )

        # Simple noise schedule (cosine)
        self.register_buffer("betas", self._cosine_beta_schedule(timesteps=1000))
        self.register_buffer("alphas", 1.0 - self.betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(self.alphas, dim=0))

        print(
            f"🔥 Added {sum(p.numel() for p in self.diffusion_head.parameters())} trainable diffusion parameters"
        )
        print(f"📏 Model dimensions: hidden={self.hidden_size}, vocab={self.vocab_size}")

    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """Simple cosine noise schedule"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def get_embeddings(self, input_ids):
        """Get SmolLM embeddings (frozen)"""
        with torch.no_grad():
            # Get embeddings from SmolLM
            embeddings = self.smollm.get_input_embeddings()(input_ids)

            # Pass through SmolLM transformer (frozen)
            outputs = self.smollm.model(inputs_embeds=embeddings)
            hidden_states = outputs.last_hidden_state

        return hidden_states

    def forward_diffusion(self, x0, t):
        """Add noise to clean text embeddings"""
        # x0: [batch, seq_len, hidden_size] - clean embeddings
        # t: [batch] - timestep

        noise = torch.randn_like(x0)

        # Get noise schedule values
        sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod[t])
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod[t])

        # Reshape for broadcasting
        sqrt_alphas_cumprod = sqrt_alphas_cumprod[:, None, None]
        sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod[:, None, None]

        # Add noise
        x_t = sqrt_alphas_cumprod * x0 + sqrt_one_minus_alphas_cumprod * noise

        return x_t, noise

    def predict_noise(self, x_t, t):
        """Predict noise using diffusion head"""
        # x_t: [batch, seq_len, hidden_size] - noisy embeddings
        # t: [batch] - timestep

        # Add timestep embedding (simple)
        t_emb = t.float().unsqueeze(-1).unsqueeze(-1)  # [batch, 1, 1]
        t_emb = t_emb.expand(-1, x_t.shape[1], 1)  # [batch, seq_len, 1]

        # Concatenate timestep (simple approach)
        x_with_t = torch.cat([x_t, t_emb / 1000.0], dim=-1)  # Normalize timestep

        # Pad to match hidden_size if needed
        if x_with_t.shape[-1] != self.hidden_size:
            padding = self.hidden_size - x_with_t.shape[-1]
            x_with_t = F.pad(x_with_t, (0, padding))

        # Predict noise
        noise_pred = self.diffusion_head(x_with_t)

        return noise_pred

    def training_step(self, input_ids):
        """Single training step"""
        batch_size = input_ids.shape[0]
        device = input_ids.device

        # Get clean embeddings from SmolLM (frozen)
        x0 = self.get_embeddings(input_ids)

        # Sample random timesteps
        t = torch.randint(0, 1000, (batch_size,), device=device)

        # Add noise
        x_t, noise = self.forward_diffusion(x0, t)

        # Predict noise
        noise_pred = self.predict_noise(x_t, t)

        # Compute loss (simplified - just MSE on embeddings)
        loss = F.mse_loss(noise_pred, noise)

        return loss

    def tokenize(self, texts, max_length=128):
        """Tokenize texts"""
        return self.tokenizer(
            texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )

    @torch.no_grad()
    def generate_sample(self, prompt="The quick brown fox", max_length=50, steps=100):
        """
        Simple generation (will implement properly in Week 2)
        For now, just test that forward pass works
        """
        # Tokenize prompt
        tokens = self.tokenize([prompt])
        input_ids = tokens["input_ids"]

        # Get embeddings
        hidden = self.get_embeddings(input_ids)

        print(f"✅ Forward pass works! Prompt: '{prompt}'")
        print(f"   Input shape: {input_ids.shape}")
        print(f"   Hidden shape: {hidden.shape}")
        print(f"   Hidden mean: {hidden.mean().item():.4f}")

        return hidden


def test_model():
    """Test that the model loads and forward pass works"""
    print("🧪 Testing SmolLM-SEDD...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")

    # Create model
    model = SmolLMSEDD()

    # Test forward pass
    test_prompts = ["Hello world", "The weather today is", "In the beginning"]

    for prompt in test_prompts:
        hidden = model.generate_sample(prompt)
        print()

    # Test training step
    print("🏋️  Testing training step...")
    tokens = model.tokenize(["Hello world", "This is a test"])
    loss = model.training_step(tokens["input_ids"])
    print(f"✅ Training step works! Loss: {loss.item():.4f}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n📊 Model Summary:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Frozen parameters: {total_params - trainable_params:,}")
    print(f"   Trainable %: {100 * trainable_params / total_params:.1f}%")

    return model


if __name__ == "__main__":
    model = test_model()
