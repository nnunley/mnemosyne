"""
Utility functions to eliminate code duplication.
Provides common validation, device management, and tensor operations.
"""

from pathlib import Path
from typing import Union

import torch


class ValidationError(Exception):
    """Custom exception for validation errors."""

    pass


class ComponentValidator:
    """Utilities for validating model components."""

    @staticmethod
    def validate_setup(model=None, optimizer=None, dataset=None, dataloader=None):
        """Validate that required components are set up."""
        if model is None:
            raise ValidationError("Model must be set up before use")

        if optimizer is None:
            raise ValidationError("Optimizer must be set up before training")

        if dataset is None:
            raise ValidationError("Dataset must be set up before training")

        if dataloader is None:
            raise ValidationError("DataLoader must be set up before training")

    @staticmethod
    def validate_model_forward(model, input_tensor, expected_output_shape=None):
        """Validate model forward pass."""
        if not hasattr(model, "forward"):
            raise ValidationError(f"Model {type(model)} must have forward method")

        try:
            output = model(input_tensor)
        except Exception as e:
            raise ValidationError(f"Model forward pass failed: {e}")

        if expected_output_shape and output.shape != expected_output_shape:
            raise ValidationError(
                f"Expected output shape {expected_output_shape}, got {output.shape}"
            )

        return output

    @staticmethod
    def validate_config_compatibility(model_config, dataset_config=None):
        """Validate configuration compatibility."""
        model_config.validate()

        if dataset_config:
            # Ensure vocab sizes match if both are specified
            if (
                hasattr(dataset_config, "vocab_size")
                and dataset_config.vocab_size != model_config.vocab_size
            ):
                raise ValidationError(
                    f"Model vocab_size ({model_config.vocab_size}) != "
                    f"dataset vocab_size ({dataset_config.vocab_size})"
                )


class DeviceManager:
    """Utilities for device management and tensor operations."""

    @staticmethod
    def get_device(preferred_device: str = "auto") -> torch.device:
        """Get the best available device."""
        if preferred_device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        else:
            return torch.device(preferred_device)

    @staticmethod
    def move_to_device(tensor_or_model, device: Union[str, torch.device]):
        """Move tensor or model to device."""
        if isinstance(device, str):
            device = torch.device(device)

        return tensor_or_model.to(device)

    @staticmethod
    def ensure_same_device(*tensors):
        """Ensure all tensors are on the same device."""
        if not tensors:
            return

        reference_device = tensors[0].device
        for i, tensor in enumerate(tensors[1:], 1):
            if tensor.device != reference_device:
                raise ValidationError(
                    f"Tensor {i} is on {tensor.device}, expected {reference_device}"
                )

    @staticmethod
    def get_optimal_dtype(device: Union[str, torch.device]) -> torch.dtype:
        """Get optimal dtype for a specific device."""
        if isinstance(device, str):
            device = torch.device(device)

        if device.type == "cuda":
            return torch.bfloat16  # CUDA supports bfloat16
        elif device.type == "mps":
            return torch.float32  # MPS doesn't support bfloat16 or float64
        else:
            return torch.float32  # Default for CPU and other devices

    @staticmethod
    def ensure_compatible_dtype(
        tensor: torch.Tensor, device: Union[str, torch.device]
    ) -> torch.Tensor:
        """Ensure tensor has compatible dtype for the target device."""
        if isinstance(device, str):
            device = torch.device(device)

        target_dtype = DeviceManager.get_optimal_dtype(device)

        # Handle MPS-specific incompatibilities
        if device.type == "mps":
            # MPS doesn't support float64, convert to float32
            if tensor.dtype == torch.float64:
                tensor = tensor.to(torch.float32)
            # MPS doesn't support bfloat16, convert to float32
            elif tensor.dtype == torch.bfloat16:
                tensor = tensor.to(torch.float32)

        return tensor


class TensorUtils:
    """Utilities for common tensor operations."""

    @staticmethod
    def safe_sample_categorical(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Safely sample from categorical distribution with temperature."""
        if temperature != 1.0:
            logits = logits / temperature

        # Prevent overflow
        logits = logits - logits.max(dim=-1, keepdim=True)[0]
        probs = torch.softmax(logits, dim=-1)

        # Add small epsilon to prevent log(0)
        probs = probs + 1e-8
        probs = probs / probs.sum(dim=-1, keepdim=True)

        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @staticmethod
    def create_padding_mask(input_ids: torch.Tensor, pad_token_id: int = 0) -> torch.Tensor:
        """Create padding mask for attention."""
        return (input_ids != pad_token_id).unsqueeze(1).unsqueeze(2)

    @staticmethod
    def truncate_or_pad(
        tensor: torch.Tensor, target_length: int, pad_value: int = 0
    ) -> torch.Tensor:
        """Truncate or pad tensor to target length."""
        current_length = tensor.shape[-1]

        if current_length > target_length:
            return tensor[..., :target_length]
        elif current_length < target_length:
            pad_shape = list(tensor.shape)
            pad_shape[-1] = target_length - current_length
            padding = torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
            return torch.cat([tensor, padding], dim=-1)
        else:
            return tensor


class FileUtils:
    """Utilities for file operations."""

    @staticmethod
    def ensure_dir(path: Union[str, Path]) -> Path:
        """Ensure directory exists."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def safe_save_checkpoint(state_dict: dict, checkpoint_path: Union[str, Path]) -> None:
        """Safely save checkpoint with atomic write."""
        checkpoint_path = Path(checkpoint_path)
        temp_path = checkpoint_path.with_suffix(".tmp")

        try:
            torch.save(state_dict, temp_path)
            temp_path.rename(checkpoint_path)
        except Exception as e:
            if temp_path.exists():
                temp_path.unlink()
            raise e

    @staticmethod
    def safe_load_checkpoint(checkpoint_path: Union[str, Path], map_location=None) -> dict:
        """Safely load checkpoint with validation."""
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        try:
            checkpoint = torch.load(checkpoint_path, map_location=map_location)
        except Exception as e:
            raise ValidationError(f"Failed to load checkpoint: {e}")

        # Validate checkpoint structure
        required_keys = ["model_state_dict", "optimizer_state_dict", "epoch", "loss"]
        missing_keys = [key for key in required_keys if key not in checkpoint]

        if missing_keys:
            raise ValidationError(f"Checkpoint missing required keys: {missing_keys}")

        return checkpoint


class ModelUtils:
    """Utilities for model operations."""

    @staticmethod
    def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in model.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in model.parameters())

    @staticmethod
    def freeze_parameters(model: torch.nn.Module, freeze: bool = True) -> None:
        """Freeze or unfreeze model parameters."""
        for param in model.parameters():
            param.requires_grad = not freeze

    @staticmethod
    def get_model_size_mb(model: torch.nn.Module) -> float:
        """Get model size in megabytes."""
        param_size = 0
        buffer_size = 0

        for param in model.parameters():
            param_size += param.nelement() * param.element_size()

        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        return (param_size + buffer_size) / 1024 / 1024


class TextChunk:
    """Represents a chunk of text with metadata."""

    def __init__(
        self,
        text: str,
        start_idx: int,
        end_idx: int,
        context_before: str = "",
        context_after: str = "",
        chunk_id: int = 0,
        total_chunks: int = 1,
    ):
        self.text = text
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.context_before = context_before
        self.context_after = context_after
        self.chunk_id = chunk_id
        self.total_chunks = total_chunks

    def get_contextual_text(self) -> str:
        """Get text with context for generation."""
        return f"{self.context_before}{self.text}{self.context_after}"

    def __repr__(self):
        return f"TextChunk(id={self.chunk_id}/{self.total_chunks}, len={len(self.text)})"


class IntelligentTextChunker:
    """Intelligent text chunking system for large text processing."""

    def __init__(
        self,
        max_chunk_size: int = 1024,
        overlap_size: int = 128,
        context_size: int = 64,
        preserve_sentences: bool = True,
    ):
        self.max_chunk_size = max_chunk_size
        self.overlap_size = overlap_size
        self.context_size = context_size
        self.preserve_sentences = preserve_sentences

    def _find_sentence_boundaries(self, text: str) -> list[int]:
        """Find sentence boundaries in text."""
        import re

        sentence_endings = re.finditer(r"[.!?]+\s+", text)
        boundaries = [0]
        for match in sentence_endings:
            boundaries.append(match.end())
        boundaries.append(len(text))
        return boundaries

    def _find_optimal_split_point(self, text: str, preferred_split: int) -> int:
        """Find optimal split point preserving sentence boundaries."""
        if not self.preserve_sentences:
            return preferred_split

        boundaries = self._find_sentence_boundaries(text)

        best_boundary = preferred_split
        min_distance = float("inf")

        for boundary in boundaries:
            distance = abs(boundary - preferred_split)
            if distance < min_distance and boundary <= len(text):
                min_distance = distance
                best_boundary = boundary

        return best_boundary

    def chunk_text(self, text: str) -> list[TextChunk]:
        """Split text into intelligent chunks with context preservation."""
        if len(text) <= self.max_chunk_size:
            return [TextChunk(text, 0, len(text), chunk_id=0, total_chunks=1)]

        chunks = []
        current_pos = 0
        chunk_id = 0

        while current_pos < len(text):
            chunk_end = min(current_pos + self.max_chunk_size, len(text))

            if chunk_end < len(text):
                chunk_end = (
                    self._find_optimal_split_point(
                        text[current_pos : current_pos + self.max_chunk_size + 100],
                        self.max_chunk_size,
                    )
                    + current_pos
                )

            chunk_text = text[current_pos:chunk_end]

            context_before = ""
            context_after = ""

            if current_pos > 0:
                context_start = max(0, current_pos - self.context_size)
                context_before = text[context_start:current_pos]

            if chunk_end < len(text):
                context_end = min(len(text), chunk_end + self.context_size)
                context_after = text[chunk_end:context_end]

            chunks.append(
                TextChunk(
                    text=chunk_text,
                    start_idx=current_pos,
                    end_idx=chunk_end,
                    context_before=context_before,
                    context_after=context_after,
                    chunk_id=chunk_id,
                    total_chunks=0,
                )
            )

            # Move to next position with overlap, ensuring progress
            next_pos = chunk_end - self.overlap_size
            if next_pos <= current_pos:
                # Ensure we always make progress to avoid infinite loops
                next_pos = current_pos + 1

            current_pos = next_pos
            if current_pos >= len(text):
                break

            chunk_id += 1

        for chunk in chunks:
            chunk.total_chunks = len(chunks)

        return chunks

    def merge_chunks(self, chunks: list[TextChunk]) -> str:
        """Merge chunks back into complete text."""
        if not chunks:
            return ""

        merged_text = ""
        last_end = 0

        for chunk in sorted(chunks, key=lambda x: x.start_idx):
            if chunk.start_idx > last_end:
                merged_text += chunk.text
            else:
                overlap_start = last_end - chunk.start_idx
                merged_text += chunk.text[overlap_start:]
            last_end = chunk.end_idx

        return merged_text


class ConversationalContext:
    """Manages conversational context for multi-turn interactions."""

    def __init__(self, max_context_length: int = 2048, context_window_ratio: float = 0.3):
        self.max_context_length = max_context_length
        self.context_window_ratio = context_window_ratio
        self.conversation_history = []

    def add_turn(self, user_input: str, assistant_response: str):
        """Add a conversational turn to history."""
        self.conversation_history.append(
            {
                "user": user_input,
                "assistant": assistant_response,
                "timestamp": len(self.conversation_history),
            }
        )

    def get_context_for_generation(self, current_prompt: str) -> str:
        """Get relevant context for current generation."""
        if not self.conversation_history:
            return current_prompt

        context_budget = int(self.max_context_length * self.context_window_ratio)

        relevant_history = []
        current_length = len(current_prompt)

        for turn in reversed(self.conversation_history):
            turn_text = f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"
            if current_length + len(turn_text) > context_budget:
                break
            relevant_history.insert(0, turn_text)
            current_length += len(turn_text)

        context_text = "".join(relevant_history)
        return f"{context_text}User: {current_prompt}\nAssistant: "

    def clear_context(self):
        """Clear conversation history."""
        self.conversation_history = []

    def get_context_summary(self) -> str:
        """Get a summary of the current context."""
        if not self.conversation_history:
            return "No conversation history"

        return f"Conversation with {len(self.conversation_history)} turns"


# Convenience functions for common operations
def validate_components(**components):
    """Validate multiple components at once."""
    ComponentValidator.validate_setup(**components)


def move_to_device(obj, device):
    """Move object to device."""
    return DeviceManager.move_to_device(obj, device)


def safe_categorical_sample(logits, temperature=1.0):
    """Safe categorical sampling."""
    return TensorUtils.safe_sample_categorical(logits, temperature)


def ensure_directory(path):
    """Ensure directory exists."""
    return FileUtils.ensure_dir(path)


def chunk_text_intelligently(
    text: str,
    max_chunk_size: int = 1024,
    overlap_size: int = 128,
    context_size: int = 64,
    preserve_sentences: bool = True,
) -> list[TextChunk]:
    """Convenience function for intelligent text chunking."""
    chunker = IntelligentTextChunker(
        max_chunk_size=max_chunk_size,
        overlap_size=overlap_size,
        context_size=context_size,
        preserve_sentences=preserve_sentences,
    )
    return chunker.chunk_text(text)


def create_conversational_context(
    max_context_length: int = 2048, context_window_ratio: float = 0.3
) -> ConversationalContext:
    """Convenience function for creating conversational context."""
    return ConversationalContext(
        max_context_length=max_context_length, context_window_ratio=context_window_ratio
    )
