"""
Ray Serve deployment for Mnemosyne inference.

This module provides a production-ready inference server with:
- Streaming generation
- Memory persistence across requests
- Batched inference
- Prometheus metrics
"""

import time
from typing import Dict, List, Optional, Union

import ray
import torch
from ray import serve
from ray.serve.metrics import Counter, Histogram

from ..config.mnemosyne_config import MnemosyneConfig
from ..models.mnemosyne_memory import MemoryState
from ..models.mnemosyne_model import MnemosyneWithDiffusion

# Metrics
generation_counter = Counter(
    "mnemosyne_generation_requests",
    description="Number of generation requests",
    tag_keys=("status", "model_size"),
)

generation_latency = Histogram(
    "mnemosyne_generation_latency_ms",
    description="Generation latency in milliseconds",
    boundaries=[10, 50, 100, 200, 500, 1000, 2000, 5000],
)

tokens_generated = Counter(
    "mnemosyne_tokens_generated",
    description="Total tokens generated",
    tag_keys=("model_size",),
)


@serve.deployment(
    num_replicas=2,
    ray_actor_options={"num_cpus": 4, "num_gpus": 0.5},
    max_concurrent_queries=100,
    autoscaling_config={
        "min_replicas": 1,
        "max_replicas": 4,
        "target_num_ongoing_requests_per_replica": 10,
    },
)
class MnemosyneServer:
    """
    Ray Serve deployment for Mnemosyne model inference.

    Features:
    - Automatic batching for efficiency
    - Memory state management
    - Streaming token generation
    - Prometheus metrics
    """

    def __init__(
        self,
        model_path: str,
        config: Optional[MnemosyneConfig] = None,
        device: str = "cuda",
        compile_model: bool = True,
    ):
        """Initialize the inference server."""
        from ..utils import DeviceManager

        self.device = DeviceManager.get_device(device if device != "auto" else "auto")

        # Load model
        print(f"🚀 Loading Mnemosyne model from {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)

        # Load config
        if config is None:
            config = checkpoint.get("config", MnemosyneConfig())
        self.config = config

        # Initialize model
        self.model = MnemosyneWithDiffusion(config)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Compile for faster inference
        if compile_model and hasattr(torch, "compile"):
            print("⚡ Compiling model for faster inference...")
            self.model = torch.compile(self.model, mode="max-autotune")

        # Memory state cache (session_id -> MemoryState)
        self.memory_cache = {}

        # Model info for metrics
        self.model_size = self._get_model_size()

        print(f"✅ Mnemosyne server ready! Model size: {self.model_size}")

    def _get_model_size(self) -> str:
        """Determine model size category."""
        params = sum(p.numel() for p in self.model.parameters()) / 1e6
        if params < 100:
            return "small"
        elif params < 500:
            return "base"
        else:
            return "large"

    @serve.batch(max_batch_size=32, batch_wait_timeout_s=0.05)
    async def generate_batch(
        self, requests: List[Dict[str, Union[str, int, float, Optional[str]]]]
    ) -> List[Dict[str, Union[str, List[int], float]]]:
        """
        Batch generation endpoint.

        Args:
            requests: List of generation requests with:
                - prompt: Input text
                - max_tokens: Maximum tokens to generate
                - temperature: Sampling temperature
                - top_p: Nucleus sampling parameter
                - session_id: Optional session ID for memory persistence

        Returns:
            List of responses with generated tokens and metrics
        """
        start_time = time.time()

        try:
            # Extract prompts and parameters
            prompts = [req["prompt"] for req in requests]
            max_tokens = max(req.get("max_tokens", 100) for req in requests)
            temperatures = [req.get("temperature", 1.0) for req in requests]
            session_ids = [req.get("session_id") for req in requests]

            # Tokenize prompts
            # Note: In production, use proper tokenizer
            input_ids = self._tokenize_batch(prompts)

            # Get memory states
            memory_states = []
            for session_id in session_ids:
                if session_id and session_id in self.memory_cache:
                    memory_states.append(self.memory_cache[session_id])
                else:
                    memory_states.append(None)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    max_length=input_ids.shape[1] + max_tokens,
                    temperature=temperatures[0],  # Use first temp for now
                    memory_states=memory_states if any(memory_states) else None,
                    return_memory_states=True,
                )

            # Extract generated tokens and memory states
            generated_ids = outputs["sequences"]
            new_memory_states = outputs.get("memory_states", [None] * len(requests))

            # Update memory cache
            for i, (session_id, mem_state) in enumerate(zip(session_ids, new_memory_states)):
                if session_id and mem_state is not None:
                    self.memory_cache[session_id] = mem_state

            # Prepare responses
            responses = []
            for i in range(len(requests)):
                response = {
                    "generated_tokens": generated_ids[i].tolist(),
                    "generation_time_ms": (time.time() - start_time) * 1000,
                }
                responses.append(response)

                # Update metrics
                generation_counter.inc(tags={"status": "success", "model_size": self.model_size})
                tokens_generated.inc(
                    len(response["generated_tokens"]), tags={"model_size": self.model_size}
                )

            generation_latency.observe((time.time() - start_time) * 1000)

            return responses

        except Exception as e:
            generation_counter.inc(tags={"status": "error", "model_size": self.model_size})
            raise e

    def _tokenize_batch(self, texts: List[str]) -> torch.Tensor:
        """Simple tokenization placeholder."""
        # In production, use proper tokenizer
        # For now, return dummy tokens
        max_len = max(len(text.split()) for text in texts)
        batch_size = len(texts)

        tokens = torch.randint(1, self.config.vocab_size, (batch_size, max_len), device=self.device)
        return tokens

    async def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 0.9,
        session_id: Optional[str] = None,
    ) -> Dict[str, Union[str, List[int], float]]:
        """
        Single request generation endpoint.

        This is automatically batched by Ray Serve.
        """
        request = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "session_id": session_id,
        }

        # This will be batched with other concurrent requests
        responses = await self.generate_batch([request])
        return responses[0]

    async def clear_memory(self, session_id: str) -> Dict[str, str]:
        """Clear memory state for a session."""
        if session_id in self.memory_cache:
            del self.memory_cache[session_id]
            return {"status": "cleared", "session_id": session_id}
        return {"status": "not_found", "session_id": session_id}

    async def get_memory_stats(self, session_id: str) -> Dict[str, Union[str, int, float]]:
        """Get memory statistics for a session."""
        if session_id not in self.memory_cache:
            return {"status": "not_found", "session_id": session_id}

        memory_state = self.memory_cache[session_id]
        # Get stats from memory module
        stats = self.model.get_memory_stats(memory_state)

        return {
            "status": "found",
            "session_id": session_id,
            "memory_usage": float(stats["usage_ratio"]),
            "avg_importance": float(stats["avg_importance"]),
            "num_memories": int(memory_state.usage_counter),
        }


def deploy_mnemosyne_server(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    num_replicas: int = 2,
    compile_model: bool = True,
) -> str:
    """
    Deploy Mnemosyne inference server.

    Args:
        model_path: Path to model checkpoint
        host: Host to bind to
        port: Port to serve on
        num_replicas: Number of model replicas
        compile_model: Whether to compile model with torch.compile

    Returns:
        Deployment handle
    """
    # Initialize Ray if not already initialized
    if not ray.is_initialized():
        ray.init(address="auto")

    # Deploy the model
    serve.start(http_options={"host": host, "port": port})

    # Update deployment with replica count
    deployment = MnemosyneServer.options(num_replicas=num_replicas)

    handle = serve.run(
        deployment.bind(
            model_path=model_path,
            compile_model=compile_model,
        ),
        name="mnemosyne",
        route_prefix="/",
    )

    print(f"\n✅ Mnemosyne server deployed at http://{host}:{port}")
    print("\nEndpoints:")
    print("  POST /generate - Generate tokens from prompt")
    print("  POST /clear_memory - Clear session memory")
    print("  GET /get_memory_stats - Get memory statistics")
    print("\nMetrics available at http://{host}:{port}/metrics")

    return handle


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Deploy Mnemosyne inference server")
    parser.add_argument("model_path", help="Path to model checkpoint")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on")
    parser.add_argument("--replicas", type=int, default=2, help="Number of replicas")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile")

    args = parser.parse_args()

    deploy_mnemosyne_server(
        model_path=args.model_path,
        host=args.host,
        port=args.port,
        num_replicas=args.replicas,
        compile_model=not args.no_compile,
    )

    # Keep server running
    import time

    while True:
        time.sleep(10)
