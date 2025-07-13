#!/usr/bin/env python3
"""
Example client for Mnemosyne inference server.

Shows how to:
- Generate text with streaming
- Use memory persistence across requests
- Monitor generation metrics
"""

import asyncio
import time
from typing import Optional

import aiohttp
import requests


class MnemosyneClient:
    """Client for interacting with Mnemosyne inference server."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize client with server URL."""
        self.base_url = base_url
        self.session = None

    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()

    async def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 0.9,
        session_id: Optional[str] = None,
    ) -> dict:
        """
        Generate text from a prompt.

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0-2)
            top_p: Nucleus sampling parameter
            session_id: Optional session ID for memory persistence

        Returns:
            Response with generated tokens and timing
        """
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

        if session_id:
            payload["session_id"] = session_id

        async with self.session.post(f"{self.base_url}/generate", json=payload) as response:
            return await response.json()

    async def clear_memory(self, session_id: str) -> dict:
        """Clear memory for a session."""
        async with self.session.post(
            f"{self.base_url}/clear_memory", json={"session_id": session_id}
        ) as response:
            return await response.json()

    async def get_memory_stats(self, session_id: str) -> dict:
        """Get memory statistics for a session."""
        async with self.session.get(
            f"{self.base_url}/get_memory_stats", params={"session_id": session_id}
        ) as response:
            return await response.json()


async def demo_basic_generation():
    """Demonstrate basic text generation."""
    print("🚀 Basic Generation Demo")
    print("=" * 50)

    async with MnemosyneClient() as client:
        prompt = "The future of artificial intelligence is"

        print(f"\nPrompt: '{prompt}'")
        print("\nGenerating...")

        response = await client.generate(
            prompt=prompt,
            max_tokens=50,
            temperature=0.8,
        )

        print(f"\n✅ Generated in {response['generation_time_ms']:.1f}ms")
        print(f"Tokens: {response['generated_tokens'][:10]}... (showing first 10)")


async def demo_memory_persistence():
    """Demonstrate memory persistence across requests."""
    print("\n🧠 Memory Persistence Demo")
    print("=" * 50)

    session_id = "demo_session_001"

    async with MnemosyneClient() as client:
        # First request - introduce a fact
        prompt1 = "My name is Alice and I work at OpenAI on language models."
        print(f"\nRequest 1: '{prompt1}'")

        response1 = await client.generate(
            prompt=prompt1,
            max_tokens=30,
            session_id=session_id,
        )
        print(f"✅ Generated in {response1['generation_time_ms']:.1f}ms")

        # Check memory stats
        stats = await client.get_memory_stats(session_id)
        print("\nMemory stats after request 1:")
        print(f"  - Memories stored: {stats.get('num_memories', 0)}")
        print(f"  - Memory usage: {stats.get('memory_usage', 0):.1%}")
        print(f"  - Avg importance: {stats.get('avg_importance', 0):.3f}")

        # Second request - reference the fact
        prompt2 = "What is my name and where do I work?"
        print(f"\nRequest 2: '{prompt2}'")

        response2 = await client.generate(
            prompt=prompt2,
            max_tokens=30,
            session_id=session_id,
        )
        print(f"✅ Generated in {response2['generation_time_ms']:.1f}ms")

        # Clear memory
        print(f"\nClearing memory for session {session_id}...")
        clear_response = await client.clear_memory(session_id)
        print(f"✅ Memory cleared: {clear_response}")


async def demo_parallel_requests():
    """Demonstrate parallel request handling."""
    print("\n⚡ Parallel Requests Demo")
    print("=" * 50)

    prompts = [
        "The weather today is",
        "My favorite programming language is",
        "The best way to learn is",
        "In the future, robots will",
        "The meaning of life is",
    ]

    async with MnemosyneClient() as client:
        print(f"\nSending {len(prompts)} parallel requests...")

        start_time = time.time()

        # Send all requests in parallel
        tasks = [client.generate(prompt=p, max_tokens=20, temperature=0.9) for p in prompts]

        responses = await asyncio.gather(*tasks)

        total_time = (time.time() - start_time) * 1000

        print(f"\n✅ All requests completed in {total_time:.1f}ms")
        print(f"Average time per request: {total_time/len(prompts):.1f}ms")

        for i, (prompt, response) in enumerate(zip(prompts, responses)):
            print(f"\n{i+1}. '{prompt}' → {response['generation_time_ms']:.1f}ms")


def check_server_health(base_url: str = "http://localhost:8000") -> bool:
    """Check if the server is healthy."""
    try:
        response = requests.get(f"{base_url}/healthz", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


async def main():
    """Run all demos."""
    # Check server health
    if not check_server_health():
        print("❌ Mnemosyne server is not running!")
        print("Start it with: python -m src.serving.mnemosyne_serve <model_path>")
        return

    print("✅ Mnemosyne server is healthy!\n")

    # Run demos
    await demo_basic_generation()
    await demo_memory_persistence()
    await demo_parallel_requests()

    print("\n🎉 All demos completed!")


if __name__ == "__main__":
    asyncio.run(main())
