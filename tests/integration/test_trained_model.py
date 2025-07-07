#!/usr/bin/env python3
"""
Test the trained Mercury model with proper configuration.
"""

import torch
from transformers import AutoTokenizer
from src.models.mercury import MercuryModel
from src.config import ModelConfig
from src.conversational import ConversationalInterface

def main():
    print("🧪 Testing Trained Mercury Model")
    print("=" * 40)
    
    # Use the EXACT same config as training
    model_config = ModelConfig(
        vocab_size=50257,  # GPT-2 tokenizer
        d_model=512,       # Model dimension
        num_layers=6,      # Number of layers
        num_heads=8,       # Attention heads
        max_seq_len=256,   # Same as training!
        timesteps=100,     # Reduced timesteps
        schedule_type="cosine",
        dropout=0.1,
    )
    
    print(f"📊 Loading model with config:")
    print(f"   • Vocab size: {model_config.vocab_size:,}")
    print(f"   • Model dim: {model_config.d_model}")
    print(f"   • Layers: {model_config.num_layers}")
    print(f"   • Max seq len: {model_config.max_seq_len}")
    
    # Load model
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = MercuryModel(config=model_config)
    
    # Load checkpoint
    try:
        checkpoint = torch.load("checkpoints/best_model.pt", map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        model.eval()
        
        print(f"✅ Model loaded successfully!")
        print(f"   • Training epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"   • Training loss: {checkpoint.get('loss', 'unknown'):.4f}")
        print(f"   • Device: {device}")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False
    
    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("✅ Tokenizer loaded")
    except Exception as e:
        print(f"❌ Error loading tokenizer: {e}")
        return False
    
    # Test basic generation
    print("\n🎯 Testing Basic Generation...")
    try:
        prompt = "def hello_world():"
        prompt_tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            generated = model.sample(
                batch_size=1,
                seq_len=50,  # Shorter for testing
                num_steps=20,  # Fewer steps for speed
                temperature=0.8,
                prompt_tokens=prompt_tokens,
                prompt_length=prompt_tokens.shape[1]
            )
        
        generated_text = tokenizer.decode(generated[0], skip_special_tokens=True)
        print(f"📝 Prompt: {prompt}")
        print(f"🤖 Generated: {generated_text}")
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
        return False
    
    # Test conversational interface
    print("\n💬 Testing Conversational Interface...")
    try:
        interface = ConversationalInterface(
            model=model,
            tokenizer=tokenizer,
            max_context_length=200,  # Smaller for our model
            max_response_length=50,  # Smaller responses
        )
        
        response = interface.chat(
            "Write a simple Python function",
            max_length=40,
            temperature=0.7
        )
        print(f"🗣️ Chat response: {response[:100]}...")
        
    except Exception as e:
        print(f"❌ Chat failed: {e}")
        return False
    
    print("\n📈 Training Recommendations:")
    print("   Current loss (4.45) is quite high. For better results:")
    print("   • Target loss: <2.0 for decent quality, <1.5 for good quality")
    print("   • Increase epochs: Try 10-20 epochs")
    print("   • Increase dataset: Use 5,000-10,000 samples")
    print("   • Lower learning rate: Try 1e-4 instead of 5e-4")
    print("   • Longer training: ~30-60 minutes for better results")
    
    print("\n🚀 Model is functional but needs more training for coherent output!")
    return True

if __name__ == "__main__":
    main()