#!/usr/bin/env python3
"""
Demo script for Mercury conversational interface.
Shows how to use the conversational AI capabilities.
"""

import torch
from transformers import AutoTokenizer
from src.models.mercury import MercuryModel
from src.conversational import ConversationalInterface, ConversationalCLI, create_conversational_interface
from src.config import ModelConfig
from src.utils import chunk_text_intelligently


def demo_basic_conversation():
    """Demonstrate basic conversational capabilities."""
    print("=== Basic Conversation Demo ===")
    
    # Initialize model and tokenizer
    config = ModelConfig()
    model = MercuryModel(config=config)
    
    # Use a simple tokenizer for demo (in practice, use a proper tokenizer)
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except:
        print("Warning: Using mock tokenizer for demo")
        class MockTokenizer:
            def encode(self, text, return_tensors=None):
                # Simple word-based tokenization for demo
                tokens = text.split()
                token_ids = [hash(token) % 1000 for token in tokens]
                if return_tensors == "pt":
                    return torch.tensor([token_ids])
                return token_ids
            
            def decode(self, token_ids, skip_special_tokens=True):
                # Simple reverse mapping for demo
                if torch.is_tensor(token_ids):
                    token_ids = token_ids.tolist()
                return " ".join([f"word_{tid}" for tid in token_ids])
        
        tokenizer = MockTokenizer()
    
    # Create conversational interface
    interface = ConversationalInterface(
        model=model,
        tokenizer=tokenizer,
        max_context_length=1024,
        max_response_length=256,
        default_temperature=0.8,
        default_num_steps=20,
    )
    
    # Demo conversation
    print("\n--- Simulated Conversation ---")
    
    conversations = [
        "Hello! How are you today?",
        "Can you tell me about diffusion models?",
        "That's interesting. How do they work?",
        "Can you give me a longer explanation?",
    ]
    
    for i, user_input in enumerate(conversations):
        print(f"\nTurn {i+1}:")
        print(f"User: {user_input}")
        
        try:
            # For demo purposes, we'll simulate responses since the model isn't trained
            if i == 0:
                response = "Hello! I'm doing well, thank you for asking. I'm a Mercury diffusion model designed for conversational AI. How can I help you today?"
            elif i == 1:
                response = "Diffusion models are a type of generative model that learn to create data by gradually denoising random noise. They work by learning to reverse a diffusion process that gradually adds noise to data."
            elif i == 2:
                response = "Diffusion models work in two phases: forward diffusion and reverse diffusion. In forward diffusion, noise is gradually added to clean data. In reverse diffusion, the model learns to remove this noise step by step."
            else:
                response = interface.generate_long_response(
                    user_input=user_input,
                    target_length=512,
                    temperature=0.8,
                )
            
            print(f"Assistant: {response}")
            
            # Add to conversation history manually for demo
            interface.context.add_turn(user_input, response)
            
        except Exception as e:
            print(f"Error generating response: {e}")
            print("Note: This is expected in demo mode without a trained model")
    
    print(f"\nConversation summary: {interface.get_context_summary()}")


def demo_text_chunking():
    """Demonstrate intelligent text chunking."""
    print("\n=== Text Chunking Demo ===")
    
    # Sample long text
    long_text = """
    Diffusion models are a class of generative models that have gained significant attention in recent years. 
    They work by learning to reverse a diffusion process that gradually adds noise to data. This approach has 
    proven to be highly effective for generating high-quality images, text, and other types of data.
    
    The training process involves two main phases. In the forward diffusion phase, noise is gradually added 
    to clean data samples according to a predefined schedule. This process transforms the original data 
    distribution into a simple noise distribution. In the reverse diffusion phase, a neural network learns 
    to reverse this process, gradually removing noise to recover clean data samples.
    
    One of the key advantages of diffusion models is their stability during training. Unlike GANs, which 
    can suffer from mode collapse and training instability, diffusion models tend to train more reliably. 
    They also offer better sample quality and diversity compared to many other generative modeling approaches.
    
    Recent developments in diffusion models include improved sampling techniques, better noise schedules, 
    and applications to various domains beyond image generation. Text diffusion models, in particular, 
    have shown promise for controllable text generation and editing tasks.
    """
    
    # Demonstrate chunking
    chunks = chunk_text_intelligently(
        text=long_text.strip(),
        max_chunk_size=200,
        overlap_size=50,
        context_size=30,
        preserve_sentences=True
    )
    
    print(f"Original text length: {len(long_text)} characters")
    print(f"Number of chunks: {len(chunks)}")
    print()
    
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1}:")
        print(f"  Text: {chunk.text[:100]}...")
        print(f"  Length: {len(chunk.text)} characters")
        print(f"  Context before: {len(chunk.context_before)} chars")
        print(f"  Context after: {len(chunk.context_after)} chars")
        print(f"  Indices: {chunk.start_idx}-{chunk.end_idx}")
        print()


def demo_conversational_settings():
    """Demonstrate conversational settings management."""
    print("\n=== Conversational Settings Demo ===")
    
    # Create mock interface
    config = ModelConfig()
    model = MercuryModel(config=config)
    
    class MockTokenizer:
        def encode(self, text, return_tensors=None):
            return torch.tensor([[1, 2, 3]])
        def decode(self, token_ids, skip_special_tokens=True):
            return "mock response"
    
    interface = ConversationalInterface(
        model=model,
        tokenizer=MockTokenizer(),
    )
    
    # Show initial settings
    print("Initial settings:")
    settings = interface.get_settings()
    for key, value in settings.items():
        print(f"  {key}: {value}")
    
    # Update settings
    print("\nUpdating settings...")
    interface.update_settings(
        temperature=0.7,
        num_steps=25,
        use_chunking=False,
    )
    
    # Show updated settings
    print("Updated settings:")
    settings = interface.get_settings()
    for key, value in settings.items():
        print(f"  {key}: {value}")
    
    # Save and load conversation
    print("\nSaving conversation...")
    interface.save_conversation("demo_conversation.json")
    
    # Clear context and load
    interface.clear_context()
    print("Context cleared")
    
    interface.load_conversation("demo_conversation.json")
    print("Conversation loaded")


def demo_cli_interface():
    """Demonstrate CLI interface (interactive)."""
    print("\n=== CLI Interface Demo ===")
    print("This would start an interactive CLI session.")
    print("In a real scenario, uncomment the following lines:")
    print()
    
    # Create interface
    # interface = create_conversational_interface()
    # cli = ConversationalCLI(interface)
    # cli.run()
    
    print("CLI demo skipped in automated demo mode.")


def main():
    """Run all demos."""
    print("Mercury Conversational Interface Demo")
    print("=" * 40)
    
    try:
        demo_basic_conversation()
        demo_text_chunking()
        demo_conversational_settings()
        demo_cli_interface()
        
        print("\n" + "=" * 40)
        print("Demo completed successfully!")
        
    except Exception as e:
        print(f"\nDemo error: {e}")
        print("Note: Some errors are expected in demo mode without a trained model")


if __name__ == "__main__":
    main()