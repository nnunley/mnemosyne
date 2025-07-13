"""
Neurosymbolic Reasoning Module for Mnemosyne

Implements advanced reasoning capabilities combining:
- Latent reasoning spaces for multi-step problem solving
- Symbolic computation integration with neural processing
- Chain-of-thought generation with verification
- Abstract concept manipulation
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NeuroSymbolicConfig:
    """Configuration for neurosymbolic reasoning capabilities."""

    # Latent reasoning
    use_latent_reasoning: bool = False
    reasoning_dim: int = 512
    reasoning_layers: int = 4
    max_reasoning_steps: int = 8

    # Symbolic computation
    use_symbolic_computation: bool = False
    symbol_vocab_size: int = 1000
    symbolic_operations: List[str] = None

    # Chain-of-thought
    use_chain_of_thought: bool = False
    thought_token_id: int = 50256  # Special token for thoughts
    verification_layers: int = 2

    # Abstract concepts
    use_concept_learning: bool = False
    concept_dim: int = 256
    max_concepts: int = 100

    def __post_init__(self):
        if self.symbolic_operations is None:
            self.symbolic_operations = ["add", "multiply", "compare", "abstract", "compose"]


class LatentReasoningModule(nn.Module):
    """
    Latent Reasoning Module for multi-step problem solving.

    Creates a separate latent space for reasoning that can perform
    multiple computation steps before generating the final answer.
    """

    def __init__(self, d_model: int, config: NeuroSymbolicConfig):
        super().__init__()
        self.config = config
        self.d_model = d_model

        # Project to reasoning space
        self.to_reasoning = nn.Linear(d_model, config.reasoning_dim)
        self.from_reasoning = nn.Linear(config.reasoning_dim, d_model)

        # Reasoning transformer layers
        reasoning_layer = nn.TransformerEncoderLayer(
            d_model=config.reasoning_dim,
            nhead=config.reasoning_dim // 64,  # 64-dim per head
            dim_feedforward=config.reasoning_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.reasoning_transformer = nn.TransformerEncoder(
            reasoning_layer, num_layers=config.reasoning_layers
        )

        # Step controller - decides when to continue reasoning
        self.step_controller = nn.Sequential(
            nn.Linear(config.reasoning_dim, config.reasoning_dim // 2),
            nn.ReLU(),
            nn.Linear(config.reasoning_dim // 2, 2),  # [continue, stop]
            nn.Softmax(dim=-1),
        )

        # Reasoning memory for multi-step processing
        self.reasoning_memory = nn.Parameter(
            torch.randn(1, config.max_reasoning_steps, config.reasoning_dim) * 0.02
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Perform latent reasoning with multiple steps.

        Args:
            hidden_states: Input representations [batch, seq_len, d_model]
            attention_mask: Attention mask for input

        Returns:
            Dictionary with reasoning outputs and intermediate states
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Project to reasoning space
        reasoning_states = self.to_reasoning(hidden_states)  # [batch, seq_len, reasoning_dim]

        # Initialize reasoning with input + memory
        current_reasoning = reasoning_states
        reasoning_steps = []
        step_decisions = []

        # Multi-step reasoning loop
        for step in range(self.config.max_reasoning_steps):
            # Add step-specific memory
            step_memory = self.reasoning_memory[:, step : step + 1, :].expand(
                batch_size, seq_len, -1
            )
            reasoning_input = current_reasoning + step_memory

            # Apply reasoning transformation
            reasoned_states = self.reasoning_transformer(
                reasoning_input, src_key_padding_mask=attention_mask
            )

            # Decide whether to continue reasoning
            # Use [CLS] token (first token) for decision
            step_decision = self.step_controller(reasoned_states[:, 0, :])  # [batch, 2]

            reasoning_steps.append(reasoned_states)
            step_decisions.append(step_decision)

            # Check if we should stop (majority vote to stop)
            stop_probability = step_decision[:, 1].mean()
            if stop_probability > 0.7 and step >= 2:  # Minimum 2 steps
                break

            current_reasoning = reasoned_states

        # Use final reasoning state
        final_reasoning = reasoning_steps[-1]

        # Project back to model dimension
        enhanced_states = self.from_reasoning(final_reasoning)

        # Residual connection
        output_states = hidden_states + enhanced_states

        return {
            "hidden_states": output_states,
            "reasoning_steps": reasoning_steps,
            "step_decisions": torch.stack(step_decisions, dim=1),  # [batch, steps, 2]
            "num_reasoning_steps": len(reasoning_steps),
        }


class SymbolicComputationModule(nn.Module):
    """
    Symbolic Computation Module for structured reasoning.

    Enables the model to perform explicit symbolic operations
    while maintaining end-to-end differentiability.
    """

    def __init__(self, d_model: int, config: NeuroSymbolicConfig):
        super().__init__()
        self.config = config
        self.d_model = d_model

        # Symbol embedding space
        self.symbol_embeddings = nn.Embedding(config.symbol_vocab_size, d_model)

        # Operation networks for each symbolic operation
        self.operation_networks = nn.ModuleDict()
        for op in config.symbolic_operations:
            self.operation_networks[op] = nn.Sequential(
                nn.Linear(d_model * 2, d_model),  # Binary operations
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )

        # Operation selector
        self.operation_selector = nn.Sequential(
            nn.Linear(d_model, len(config.symbolic_operations)), nn.Softmax(dim=-1)
        )

        # Symbol-to-neural bridge
        self.neural_to_symbol = nn.Linear(d_model, config.symbol_vocab_size)
        self.symbol_to_neural = nn.Linear(config.symbol_vocab_size, d_model)

    def forward(
        self, hidden_states: torch.Tensor, perform_symbolic_ops: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Perform symbolic computation on neural representations.

        Args:
            hidden_states: Neural representations [batch, seq_len, d_model]
            perform_symbolic_ops: Whether to apply symbolic operations

        Returns:
            Enhanced representations with symbolic computation
        """
        if not perform_symbolic_ops:
            return {"hidden_states": hidden_states}

        batch_size, seq_len, _ = hidden_states.shape

        # Convert neural states to symbolic probabilities
        symbol_logits = self.neural_to_symbol(hidden_states)  # [batch, seq_len, symbol_vocab]
        symbol_probs = F.softmax(symbol_logits, dim=-1)

        # Convert back to neural (soft symbolic embeddings)
        symbolic_states = torch.matmul(
            symbol_probs, self.symbol_embeddings.weight
        )  # [batch, seq_len, d_model]

        # Select operations to perform
        operation_weights = self.operation_selector(hidden_states.mean(dim=1))  # [batch, num_ops]

        # Apply weighted combination of symbolic operations
        enhanced_states = hidden_states.clone()

        for i, op_name in enumerate(self.config.symbolic_operations):
            # Create pairwise combinations for binary operations
            if seq_len > 1:
                # Take adjacent pairs for operations
                left_states = symbolic_states[:, :-1, :]  # [batch, seq_len-1, d_model]
                right_states = symbolic_states[:, 1:, :]  # [batch, seq_len-1, d_model]

                # Concatenate for binary operation
                paired_input = torch.cat(
                    [left_states, right_states], dim=-1
                )  # [batch, seq_len-1, 2*d_model]

                # Apply operation
                op_result = self.operation_networks[op_name](
                    paired_input
                )  # [batch, seq_len-1, d_model]

                # Pad to match original sequence length
                op_result = F.pad(op_result, (0, 0, 0, 1, 0, 0))  # Add one position at the end

                # Weight by operation probability
                op_weight = operation_weights[:, i : i + 1, None]  # [batch, 1, 1]
                enhanced_states = enhanced_states + op_weight * op_result

        # Residual connection and normalization
        output_states = F.layer_norm(
            enhanced_states + hidden_states, normalized_shape=[self.d_model]
        )

        return {
            "hidden_states": output_states,
            "symbol_logits": symbol_logits,
            "operation_weights": operation_weights,
            "symbolic_states": symbolic_states,
        }


class ChainOfThoughtModule(nn.Module):
    """
    Chain-of-Thought Generation with Verification.

    Generates intermediate reasoning steps and verifies their correctness
    before proceeding to the final answer.
    """

    def __init__(self, d_model: int, config: NeuroSymbolicConfig):
        super().__init__()
        self.config = config
        self.d_model = d_model

        # Thought generation layers
        self.thought_generator = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=d_model,
                    nhead=d_model // 64,
                    dim_feedforward=d_model * 4,
                    dropout=0.1,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(config.verification_layers)
            ]
        )

        # Thought verification network
        self.thought_verifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.ReLU(), nn.Linear(d_model // 2, 1), nn.Sigmoid()
        )

        # Special token embeddings for thoughts
        self.thought_token_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Confidence estimation
        self.confidence_estimator = nn.Sequential(
            nn.Linear(d_model, d_model // 4), nn.ReLU(), nn.Linear(d_model // 4, 1), nn.Sigmoid()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        generate_thoughts: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate and verify chain-of-thought reasoning.

        Args:
            hidden_states: Input representations [batch, seq_len, d_model]
            generate_thoughts: Whether to generate intermediate thoughts
            attention_mask: Attention mask

        Returns:
            Enhanced states with chain-of-thought reasoning
        """
        if not generate_thoughts:
            return {"hidden_states": hidden_states}

        batch_size, seq_len, _ = hidden_states.shape

        # Start with input states
        current_states = hidden_states
        thought_states = []
        verification_scores = []
        confidence_scores = []

        # Generate chain of thoughts
        for layer in self.thought_generator:
            # Add thought token at the beginning
            thought_token = self.thought_token_embedding.expand(batch_size, 1, -1)
            states_with_thought = torch.cat([thought_token, current_states], dim=1)

            # Adjust attention mask for added thought token
            if attention_mask is not None:
                # Add mask for thought token (always attend)
                thought_mask = torch.ones(
                    batch_size, 1, dtype=attention_mask.dtype, device=attention_mask.device
                )
                extended_mask = torch.cat([thought_mask, attention_mask], dim=1)
            else:
                extended_mask = None

            # Generate next thought
            thought_output = layer(
                states_with_thought, memory=current_states, tgt_key_padding_mask=extended_mask
            )

            # Extract the thought (first token) and updated states
            new_thought = thought_output[:, 0:1, :]  # [batch, 1, d_model]
            updated_states = thought_output[:, 1:, :]  # [batch, seq_len, d_model]

            # Verify the generated thought
            verification_score = self.thought_verifier(new_thought).squeeze(-1)  # [batch, 1]

            # Estimate confidence
            confidence_score = self.confidence_estimator(new_thought).squeeze(-1)  # [batch, 1]

            thought_states.append(new_thought)
            verification_scores.append(verification_score)
            confidence_scores.append(confidence_score)

            # Update current states based on verification
            # Higher verification score = more influence
            verification_weight = verification_score.unsqueeze(-1)  # [batch, 1, 1]
            current_states = (
                verification_weight * updated_states + (1 - verification_weight) * current_states
            )

        # Final confidence-weighted combination
        if thought_states:
            # Simply use the final thought from the last layer
            final_thought = thought_states[-1].squeeze(1)  # [batch, d_model]
            final_confidence = confidence_scores[-1].squeeze(-1)  # [batch]

            # Integrate final thought with original states
            thought_influence = final_confidence.unsqueeze(-1).unsqueeze(-1)  # [batch, 1, 1]
            # Broadcast final thought to match current_states sequence length
            final_thought_broadcast = final_thought.unsqueeze(1).expand(
                -1, current_states.shape[1], -1
            )
            final_states = current_states + thought_influence * final_thought_broadcast

            # Prepare outputs
            all_thoughts = torch.cat(thought_states, dim=1)  # [batch, num_thoughts, d_model]
            all_confidences = torch.stack(confidence_scores, dim=1).squeeze(
                -1
            )  # [batch, num_thoughts]
        else:
            final_states = current_states
            all_thoughts = torch.empty(batch_size, 0, self.d_model, device=hidden_states.device)
            all_confidences = torch.empty(batch_size, 0, device=hidden_states.device)

        return {
            "hidden_states": final_states,
            "thought_states": all_thoughts,
            "verification_scores": torch.stack(verification_scores, dim=-1)
            if verification_scores
            else torch.empty(batch_size, 0, device=hidden_states.device),
            "confidence_scores": all_confidences,
        }


class ConceptLearningModule(nn.Module):
    """
    Abstract Concept Learning Module.

    Learns and manipulates high-level abstract concepts that can be
    composed and reused across different reasoning tasks.
    """

    def __init__(self, d_model: int, config: NeuroSymbolicConfig):
        super().__init__()
        self.config = config
        self.d_model = d_model

        # Concept memory bank
        self.concept_memory = nn.Parameter(
            torch.randn(config.max_concepts, config.concept_dim) * 0.02
        )

        # Concept detection
        self.concept_detector = nn.Sequential(
            nn.Linear(d_model, config.concept_dim),
            nn.ReLU(),
            nn.Linear(config.concept_dim, config.max_concepts),
            nn.Softmax(dim=-1),
        )

        # Concept composition
        self.concept_composer = nn.Sequential(
            nn.Linear(config.concept_dim * 2, config.concept_dim),
            nn.ReLU(),
            nn.Linear(config.concept_dim, config.concept_dim),
            nn.LayerNorm(config.concept_dim),
        )

        # Project concepts back to model dimension
        self.concept_to_model = nn.Linear(config.concept_dim, d_model)

        # Concept attention for dynamic weighting
        self.concept_attention = nn.MultiheadAttention(
            embed_dim=config.concept_dim, num_heads=config.concept_dim // 64, batch_first=True
        )

    def forward(
        self, hidden_states: torch.Tensor, use_concepts: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Learn and apply abstract concepts.

        Args:
            hidden_states: Input representations [batch, seq_len, d_model]
            use_concepts: Whether to apply concept learning

        Returns:
            Enhanced representations with concept learning
        """
        if not use_concepts:
            return {"hidden_states": hidden_states}

        batch_size, seq_len, _ = hidden_states.shape

        # Detect concepts in input
        concept_weights = self.concept_detector(hidden_states)  # [batch, seq_len, max_concepts]

        # Retrieve relevant concepts
        relevant_concepts = torch.matmul(
            concept_weights, self.concept_memory
        )  # [batch, seq_len, concept_dim]

        # Apply concept attention to focus on most relevant concepts
        attended_concepts, concept_attention_weights = self.concept_attention(
            relevant_concepts,
            self.concept_memory.unsqueeze(0).expand(batch_size, -1, -1),
            self.concept_memory.unsqueeze(0).expand(batch_size, -1, -1),
        )

        # Compose concepts hierarchically
        if seq_len > 1:
            # Pairwise concept composition
            left_concepts = attended_concepts[:, :-1, :]
            right_concepts = attended_concepts[:, 1:, :]

            composed_input = torch.cat([left_concepts, right_concepts], dim=-1)
            composed_concepts = self.concept_composer(composed_input)

            # Pad to match sequence length
            composed_concepts = F.pad(composed_concepts, (0, 0, 0, 1, 0, 0))

            # Blend composed and original concepts
            final_concepts = 0.7 * attended_concepts + 0.3 * composed_concepts
        else:
            final_concepts = attended_concepts

        # Project concepts back to model dimension
        concept_enhanced = self.concept_to_model(final_concepts)

        # Residual connection
        output_states = hidden_states + concept_enhanced

        return {
            "hidden_states": output_states,
            "concept_weights": concept_weights,
            "concept_attention_weights": concept_attention_weights,
            "final_concepts": final_concepts,
        }


class NeuroSymbolicBlock(nn.Module):
    """
    Complete Neurosymbolic Reasoning Block.

    Combines all neurosymbolic reasoning capabilities:
    - Latent reasoning for multi-step problem solving
    - Symbolic computation for structured operations
    - Chain-of-thought generation with verification
    - Abstract concept learning and composition
    """

    def __init__(self, d_model: int, config: NeuroSymbolicConfig):
        super().__init__()
        self.config = config
        self.d_model = d_model

        # Initialize modules based on configuration
        self.latent_reasoning = (
            LatentReasoningModule(d_model, config) if config.use_latent_reasoning else None
        )
        self.symbolic_computation = (
            SymbolicComputationModule(d_model, config) if config.use_symbolic_computation else None
        )
        self.chain_of_thought = (
            ChainOfThoughtModule(d_model, config) if config.use_chain_of_thought else None
        )
        self.concept_learning = (
            ConceptLearningModule(d_model, config) if config.use_concept_learning else None
        )

        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_reasoning: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Apply neurosymbolic reasoning.

        Args:
            hidden_states: Input representations [batch, seq_len, d_model]
            attention_mask: Attention mask
            use_reasoning: Whether to apply reasoning modules

        Returns:
            Enhanced representations with full neurosymbolic reasoning
        """
        current_states = hidden_states
        outputs = {"hidden_states": current_states}

        if not use_reasoning:
            return outputs

        # Apply modules in sequence

        # 1. Latent reasoning for multi-step processing
        if self.latent_reasoning is not None:
            reasoning_outputs = self.latent_reasoning(current_states, attention_mask)
            current_states = reasoning_outputs["hidden_states"]
            outputs.update(
                {f"reasoning_{k}": v for k, v in reasoning_outputs.items() if k != "hidden_states"}
            )

        # 2. Symbolic computation for structured operations
        if self.symbolic_computation is not None:
            symbolic_outputs = self.symbolic_computation(current_states)
            current_states = symbolic_outputs["hidden_states"]
            outputs.update(
                {f"symbolic_{k}": v for k, v in symbolic_outputs.items() if k != "hidden_states"}
            )

        # 3. Chain-of-thought for step-by-step reasoning
        if self.chain_of_thought is not None:
            thought_outputs = self.chain_of_thought(current_states, attention_mask=attention_mask)
            current_states = thought_outputs["hidden_states"]
            outputs.update(
                {f"thought_{k}": v for k, v in thought_outputs.items() if k != "hidden_states"}
            )

        # 4. Concept learning for abstract manipulation
        if self.concept_learning is not None:
            concept_outputs = self.concept_learning(current_states)
            current_states = concept_outputs["hidden_states"]
            outputs.update(
                {f"concept_{k}": v for k, v in concept_outputs.items() if k != "hidden_states"}
            )

        # Final normalization
        current_states = self.final_norm(current_states)
        outputs["hidden_states"] = current_states

        return outputs
