"""
LLM Service Module

This module encapsulates the interaction logic with LLM APIs.
Supports OpenAI API and Ollama.
"""

import os
from typing import Optional


class LLMService:
    """
    LLM Service Class

    Encapsulates async interaction with OpenAI API.
    Supports OpenAI and Ollama (via OpenAI-compatible API).
    """

    def __init__(self, provider: str = "ollama"):
        """
        Initialize the LLM service.

        Args:
            provider: "openai" or "ollama"
        """
        from openai import AsyncOpenAI

        if provider == "ollama":
            # Ollama provides an OpenAI-compatible API
            # trust_env=False disables system proxy to avoid local connections being intercepted
            import httpx
            http_client = httpx.AsyncClient(trust_env=False)
            self.client = AsyncOpenAI(
                base_url="http://localhost:11434/v1",
                api_key="ollama",  # Ollama doesn't require a real API key
                http_client=http_client
            )
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY environment variable is not set!\n"
                    "Please set it in .env file: OPENAI_API_KEY=your-api-key"
                )
            self.client = AsyncOpenAI(api_key=api_key)

    async def chat(
        self,
        prompt: str,
        model: str = "gpt-3.5-turbo",
        max_tokens: int = 1000
    ) -> dict:
        """
        Send a chat request to the LLM.

        Args:
            prompt: User input prompt
            model: Model name to use
            max_tokens: Maximum number of tokens to generate

        Returns:
            Dictionary containing text, model, and usage
        """
        # Call OpenAI Chat Completions API
        response = await self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=max_tokens
        )

        # Extract response content
        return {
            "text": response.choices[0].message.content,
            "model": response.model,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        }


class MockLLMService:
    """
    Mock LLM Service (for testing, no API key required)

    Use this when you don't have an OpenAI API key.
    """

    async def chat(
        self,
        prompt: str,
        model: str = "mock-model",
        max_tokens: int = 1000  # noqa: ARG002
    ) -> dict:
        """Mock LLM response"""
        _ = max_tokens  # unused but kept for API compatibility
        return {
            "text": f"[Mock Response] You said: {prompt}",
            "model": model,
            "usage": {
                "prompt_tokens": len(prompt.split()),
                "completion_tokens": 10,
                "total_tokens": len(prompt.split()) + 10
            }
        }
