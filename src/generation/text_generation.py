"""
Text and Conversation Generation for SEDD
Supports traditional text generation tasks alongside code generation
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast


@dataclass
class GenerationConfig:
    """Configuration for text generation"""

    max_length: int = 512
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_return_sequences: int = 1

    # SEDD-specific
    diffusion_steps: int = 100
    use_tweedie: bool = True
    tau_leaping: bool = True

    # Memory-specific (for Titans integration)
    use_memory: bool = False
    memory_window: int = 2048
    surprise_threshold: float = 0.1


class SEDDTextGenerator:
    """Text generation interface for SEDD models"""

    def __init__(self, model, sampler, tokenizer=None):
        """Initialize SEDD text generator.

        Args:
            model: SEDD model for text generation
            sampler: Sampler for diffusion process (e.g., TweedieSampler)
            tokenizer: Tokenizer, defaults to GPT-2 tokenizer if None
        """
        self.model = model
        self.sampler = sampler
        self.tokenizer = tokenizer or GPT2TokenizerFast.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(
        self, prompt: Union[str, List[str]], config: Optional[GenerationConfig] = None, **kwargs
    ) -> Union[str, List[str]]:
        """Generate text from prompt(s) using SEDD diffusion process.

        Args:
            prompt: Single prompt string or list of prompts
            config: Generation configuration, created from kwargs if None
            **kwargs: Configuration parameters passed to GenerationConfig

        Returns:
            Generated text string or list of strings matching input format
        """
        config = config or GenerationConfig(**kwargs)

        # Handle batch of prompts
        if isinstance(prompt, str):
            prompts = [prompt]
            single_prompt = True
        else:
            prompts = prompt
            single_prompt = False

        # Tokenize prompts
        inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=config.max_length,
            return_tensors="pt",
        )

        # Generate with SEDD
        generated_ids = self._sedd_generate(inputs.input_ids, inputs.attention_mask, config)

        # Decode outputs
        outputs = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

        return outputs[0] if single_prompt else outputs

    def _sedd_generate(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, config: GenerationConfig
    ) -> torch.Tensor:
        """Core SEDD generation logic"""
        batch_size, prompt_len = input_ids.shape
        device = input_ids.device

        # Prepare for generation
        max_new_tokens = config.max_length - prompt_len

        # Initialize with noise for unconditional parts
        full_sequence = torch.zeros(batch_size, config.max_length, dtype=torch.long, device=device)

        # Copy prompt
        full_sequence[:, :prompt_len] = input_ids

        # Fill rest with random tokens (noise)
        full_sequence[:, prompt_len:] = torch.randint(
            0, self.tokenizer.vocab_size, (batch_size, max_new_tokens), device=device
        )

        # Create mask for conditional generation
        generation_mask = torch.zeros_like(full_sequence, dtype=torch.bool)
        generation_mask[:, prompt_len:] = True

        # Run SEDD denoising
        generated = self.sampler.conditional_sample(
            full_sequence,
            generation_mask,
            steps=config.diffusion_steps,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
        )

        return generated

    def chat(
        self,
        messages: List[Dict[str, str]],
        config: Optional[GenerationConfig] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Chat-style generation with conversation history"""
        # Format messages into prompt
        prompt = self._format_chat_messages(messages, system_prompt)

        # Generate response
        response = self.generate(prompt, config)

        # Extract only the assistant's response
        return self._extract_assistant_response(response)

    def _format_chat_messages(
        self, messages: List[Dict[str, str]], system_prompt: Optional[str] = None
    ) -> str:
        """Format chat messages into a prompt"""
        formatted = []

        if system_prompt:
            formatted.append(f"System: {system_prompt}")

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            formatted.append(f"{role.capitalize()}: {content}")

        # Add assistant prompt
        formatted.append("Assistant:")

        return "\n\n".join(formatted)

    def _extract_assistant_response(self, full_response: str) -> str:
        """Extract just the assistant's response from generated text"""
        # Split by "Assistant:" and take the last part
        parts = full_response.split("Assistant:")
        if len(parts) > 1:
            return parts[-1].strip()
        return full_response

    def complete(
        self,
        text: str,
        position: Optional[int] = None,
        mask_token: str = "[MASK]",
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Complete text with masked tokens (infilling)"""
        if mask_token not in text:
            # No mask, regular generation
            return self.generate(text, config)

        # SEDD's unique capability: arbitrary position infilling
        # Split text around mask
        parts = text.split(mask_token, 1)
        if len(parts) != 2:
            return text  # Multiple masks not supported yet

        prefix, suffix = parts

        # Tokenize parts
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)

        # Create sequence with mask in middle
        masked_length = config.max_length - len(prefix_ids) - len(suffix_ids)
        masked_length = max(1, min(masked_length, 128))  # Reasonable bounds

        # Run infilling
        infilled = self._sedd_infill(prefix_ids, suffix_ids, masked_length, config)

        return self.tokenizer.decode(infilled, skip_special_tokens=True)

    def _sedd_infill(
        self,
        prefix_ids: List[int],
        suffix_ids: List[int],
        mask_length: int,
        config: GenerationConfig,
    ) -> List[int]:
        """SEDD's arbitrary position infilling"""
        device = next(self.model.parameters()).device

        # Create full sequence
        total_length = len(prefix_ids) + mask_length + len(suffix_ids)
        sequence = torch.zeros(1, total_length, dtype=torch.long, device=device)

        # Fill known parts
        sequence[0, : len(prefix_ids)] = torch.tensor(prefix_ids)
        sequence[0, -len(suffix_ids) :] = torch.tensor(suffix_ids)

        # Random fill masked region
        sequence[0, len(prefix_ids) : -len(suffix_ids)] = torch.randint(
            0, self.tokenizer.vocab_size, (mask_length,), device=device
        )

        # Create infill mask
        infill_mask = torch.zeros_like(sequence, dtype=torch.bool)
        infill_mask[0, len(prefix_ids) : -len(suffix_ids)] = True

        # Run SEDD infilling
        infilled = self.sampler.conditional_sample(
            sequence, infill_mask, steps=config.diffusion_steps, temperature=config.temperature
        )

        return infilled[0].tolist()


class ConversationGenerator(SEDDTextGenerator):
    """Extended generator for multi-turn conversations"""

    def __init__(self, model, sampler, tokenizer=None):
        super().__init__(model, sampler, tokenizer)
        self.conversation_history = []
        self.system_prompt = None

    def set_system_prompt(self, prompt: str):
        """Set system prompt for the conversation"""
        self.system_prompt = prompt

    def add_message(self, role: str, content: str):
        """Add a message to conversation history"""
        self.conversation_history.append({"role": role, "content": content})

    def generate_response(self, user_input: str, config: Optional[GenerationConfig] = None) -> str:
        """Generate response to user input"""
        # Add user message
        self.add_message("user", user_input)

        # Generate assistant response
        response = self.chat(self.conversation_history, config, self.system_prompt)

        # Add to history
        self.add_message("assistant", response)

        return response

    def reset_conversation(self):
        """Clear conversation history"""
        self.conversation_history = []

    def get_conversation_text(self) -> str:
        """Get full conversation as text"""
        return self._format_chat_messages(self.conversation_history, self.system_prompt)


# Example usage functions
def demo_text_generation():
    """Demo basic text generation"""
    # Assume model and sampler are loaded
    # generator = SEDDTextGenerator(model, sampler)

    # Simple generation
    # text = generator.generate("Once upon a time")

    # With custom config
    # config = GenerationConfig(
    #     temperature=0.7,
    #     max_length=200,
    #     diffusion_steps=50
    # )
    # text = generator.generate("The future of AI is", config)

    pass


def demo_conversation():
    """Demo conversation generation"""
    # conv = ConversationGenerator(model, sampler)
    # conv.set_system_prompt("You are a helpful AI assistant.")

    # response1 = conv.generate_response("What is machine learning?")
    # response2 = conv.generate_response("Can you give an example?")

    pass


def demo_infilling():
    """Demo SEDD's unique infilling capability"""
    # generator = SEDDTextGenerator(model, sampler)

    # text = "The capital of [MASK] is Paris."
    # completed = generator.complete(text)
    # # Output: "The capital of France is Paris."

    pass
