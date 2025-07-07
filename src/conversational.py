"""
Conversational interface system for Mercury diffusion model.
Provides high-level interfaces for conversational AI interactions.
"""

import torch
from typing import Optional, Dict, Any, List
from pathlib import Path

from .models.mercury import MercuryModel
from .utils import ConversationalContext, IntelligentTextChunker, ValidationError
from .config import ModelConfig


class ConversationalInterface:
    """
    High-level conversational interface for Mercury model.
    Handles tokenization, context management, and response generation.
    """

    def __init__(
        self,
        model: MercuryModel,
        tokenizer,
        max_context_length: int = 2048,
        max_response_length: int = 512,
        context_window_ratio: float = 0.3,
        default_temperature: float = 1.0,
        default_num_steps: int = 50,
    ):
        """
        Initialize conversational interface.

        Args:
            model: Mercury model instance
            tokenizer: Tokenizer instance (must have encode/decode methods)
            max_context_length: Maximum context length to maintain
            max_response_length: Maximum response length
            context_window_ratio: Ratio of context to use for generation
            default_temperature: Default sampling temperature
            default_num_steps: Default number of diffusion steps
        """
        self.model = model
        self.tokenizer = tokenizer
        self.max_context_length = max_context_length
        self.max_response_length = max_response_length
        self.default_temperature = default_temperature
        self.default_num_steps = default_num_steps

        # Initialize conversational context
        self.context = ConversationalContext(
            max_context_length=max_context_length,
            context_window_ratio=context_window_ratio,
        )

        # Initialize text chunker for long responses
        self.chunker = IntelligentTextChunker(
            max_chunk_size=max_response_length,
            overlap_size=64,
            context_size=32,
            preserve_sentences=True,
        )

        # Conversation settings
        self.settings = {
            "temperature": default_temperature,
            "num_steps": default_num_steps,
            "use_chunking": True,
            "preserve_context": True,
        }

    def chat(
        self,
        user_input: str,
        temperature: Optional[float] = None,
        num_steps: Optional[int] = None,
        max_length: Optional[int] = None,
        use_chunking: Optional[bool] = None,
    ) -> str:
        """
        Generate a conversational response.

        Args:
            user_input: User's input message
            temperature: Sampling temperature (uses default if None)
            num_steps: Number of diffusion steps (uses default if None)
            max_length: Maximum response length (uses default if None)
            use_chunking: Whether to use chunking for long responses

        Returns:
            Generated response text
        """
        # Use provided parameters or defaults
        temp = temperature if temperature is not None else self.settings["temperature"]
        steps = num_steps if num_steps is not None else self.settings["num_steps"]
        max_len = max_length if max_length is not None else self.max_response_length
        chunking = (
            use_chunking if use_chunking is not None else self.settings["use_chunking"]
        )

        # Validate inputs
        if not user_input.strip():
            raise ValidationError("User input cannot be empty")

        # Generate response using the model
        response = self.model.conversational_generate(
            user_input=user_input,
            tokenizer=self.tokenizer,
            context=self.context,
            max_response_length=max_len,
            num_steps=steps,
            temperature=temp,
            use_chunking=chunking,
        )

        return response

    def generate_long_response(
        self,
        user_input: str,
        target_length: int = 2048,
        temperature: Optional[float] = None,
        num_steps: Optional[int] = None,
        chunk_size: int = 512,
        preserve_context: bool = True,
    ) -> str:
        """
        Generate a long conversational response using chunking.

        Args:
            user_input: User's input message
            target_length: Target response length in tokens
            temperature: Sampling temperature
            num_steps: Number of diffusion steps
            chunk_size: Size of each generation chunk
            preserve_context: Whether to preserve context between chunks

        Returns:
            Generated long response text
        """
        # Use provided parameters or defaults
        temp = temperature if temperature is not None else self.settings["temperature"]
        steps = num_steps if num_steps is not None else self.settings["num_steps"]

        # Get contextual prompt
        contextual_prompt = self.context.get_context_for_generation(user_input)

        # Generate long response
        response = self.model.generate_long_text(
            prompt_text=contextual_prompt,
            tokenizer=self.tokenizer,
            target_length=target_length,
            chunk_size=chunk_size,
            num_steps=steps,
            temperature=temp,
            preserve_context=preserve_context,
        )

        # Extract only the response part
        response = response[len(contextual_prompt) :].strip()

        # Add to conversation history
        self.context.add_turn(user_input, response)

        return response

    def multi_turn_chat(
        self,
        conversation_turns: List[str],
        temperature: Optional[float] = None,
        num_steps: Optional[int] = None,
    ) -> List[str]:
        """
        Process multiple conversation turns in sequence.

        Args:
            conversation_turns: List of user inputs
            temperature: Sampling temperature
            num_steps: Number of diffusion steps

        Returns:
            List of generated responses
        """
        responses = []

        for user_input in conversation_turns:
            response = self.chat(
                user_input=user_input,
                temperature=temperature,
                num_steps=num_steps,
            )
            responses.append(response)

        return responses

    def clear_context(self):
        """Clear conversation history."""
        self.context.clear_context()

    def get_context_summary(self) -> str:
        """Get a summary of current conversation context."""
        return self.context.get_context_summary()

    def update_settings(self, **kwargs):
        """Update conversation settings."""
        for key, value in kwargs.items():
            if key in self.settings:
                self.settings[key] = value
            else:
                raise ValueError(f"Unknown setting: {key}")

    def get_settings(self) -> Dict[str, Any]:
        """Get current conversation settings."""
        return self.settings.copy()

    def save_conversation(self, filepath: str):
        """Save conversation history to file."""
        import json

        conversation_data = {
            "settings": self.settings,
            "history": self.context.conversation_history,
            "max_context_length": self.max_context_length,
            "max_response_length": self.max_response_length,
        }

        with open(filepath, "w") as f:
            json.dump(conversation_data, f, indent=2)

    def load_conversation(self, filepath: str):
        """Load conversation history from file."""
        import json

        with open(filepath, "r") as f:
            conversation_data = json.load(f)

        # Restore settings
        self.settings = conversation_data.get("settings", self.settings)

        # Restore conversation history
        self.context.conversation_history = conversation_data.get("history", [])

        # Update parameters if provided
        if "max_context_length" in conversation_data:
            self.max_context_length = conversation_data["max_context_length"]
        if "max_response_length" in conversation_data:
            self.max_response_length = conversation_data["max_response_length"]


class ConversationalCLI:
    """
    Command-line interface for conversational interactions.
    """

    def __init__(self, interface: ConversationalInterface):
        """
        Initialize CLI with conversational interface.

        Args:
            interface: ConversationalInterface instance
        """
        self.interface = interface
        self.running = False

    def run(self):
        """Run the conversational CLI."""
        self.running = True

        print("=== Mercury Conversational Interface ===")
        print("Type 'exit' to quit, 'help' for commands, 'clear' to clear context")
        print()

        while self.running:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() == "exit":
                    self.running = False
                    print("Goodbye!")
                    break

                if user_input.lower() == "help":
                    self._show_help()
                    continue

                if user_input.lower() == "clear":
                    self.interface.clear_context()
                    print("Context cleared.")
                    continue

                if user_input.lower() == "status":
                    self._show_status()
                    continue

                if user_input.lower().startswith("settings"):
                    self._handle_settings(user_input)
                    continue

                # Generate response
                print("Assistant: ", end="", flush=True)
                response = self.interface.chat(user_input)
                print(response)
                print()

            except KeyboardInterrupt:
                print("\nExiting...")
                self.running = False
            except Exception as e:
                print(f"Error: {e}")
                print()

    def _show_help(self):
        """Show help message."""
        print("\nAvailable commands:")
        print("  exit     - Exit the conversation")
        print("  help     - Show this help message")
        print("  clear    - Clear conversation context")
        print("  status   - Show conversation status")
        print("  settings - Show current settings")
        print("  settings <key>=<value> - Update setting")
        print()

    def _show_status(self):
        """Show conversation status."""
        print(f"\nStatus: {self.interface.get_context_summary()}")
        print(f"Settings: {self.interface.get_settings()}")
        print()

    def _handle_settings(self, command: str):
        """Handle settings commands."""
        parts = command.split(maxsplit=1)

        if len(parts) == 1:
            # Show current settings
            settings = self.interface.get_settings()
            print("\nCurrent settings:")
            for key, value in settings.items():
                print(f"  {key}: {value}")
            print()
        else:
            # Update setting
            try:
                key, value = parts[1].split("=", 1)
                key = key.strip()
                value = value.strip()

                # Try to convert to appropriate type
                if value.lower() in ["true", "false"]:
                    value = value.lower() == "true"
                elif value.replace(".", "").isdigit():
                    value = float(value) if "." in value else int(value)

                self.interface.update_settings(**{key: value})
                print(f"Updated {key} = {value}")
            except Exception as e:
                print(f"Error updating setting: {e}")
        print()


def create_conversational_interface(
    model_path: Optional[str] = None,
    config: Optional[ModelConfig] = None,
    tokenizer=None,
    device: str = "auto",
) -> ConversationalInterface:
    """
    Create a conversational interface with a Mercury model.

    Args:
        model_path: Path to saved model (optional)
        config: Model configuration (optional)
        tokenizer: Tokenizer instance
        device: Device to use ("auto", "cuda", "cpu", "mps")

    Returns:
        ConversationalInterface instance
    """
    # Load or create model
    if model_path and Path(model_path).exists():
        # Load existing model
        checkpoint = torch.load(model_path, map_location=device)
        model = MercuryModel(config=config or ModelConfig())
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        # Create new model
        model = MercuryModel(config=config or ModelConfig())

    # Move to device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    model = model.to(device)

    # Create interface
    interface = ConversationalInterface(
        model=model,
        tokenizer=tokenizer,
    )

    return interface
