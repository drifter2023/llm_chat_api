"""
FastAPI LLM Chat API Service

This file demonstrates core FastAPI concepts:
1. Routing - Define API endpoints
2. JSON Response - Automatic Pydantic model serialization
3. Async Requests - Handle IO-intensive operations with async/await
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import os
from dotenv import load_dotenv

from llm_service import LLMService, MockLLMService

# Load environment variables
load_dotenv()

# ============================================
# 1. Create FastAPI Application Instance
# ============================================
app = FastAPI(
    title="LLM Chat API",
    description="A simple LLM Chat API service",
    version="1.0.0"
)

# Initialize LLM service
# Using Ollama as backend
llm_service = LLMService(provider="ollama")


# ============================================
# 2. Define Request/Response Models (Pydantic)
# ============================================
class ChatRequest(BaseModel):
    """Chat request model"""
    prompt: str                           # User input prompt
    model: Optional[str] = "gemini-3-flash-preview"  # Optional model name
    max_tokens: Optional[int] = 1000      # Maximum tokens to generate


class ChatResponse(BaseModel):
    """Chat response model"""
    text: str           # Text returned by LLM
    model: str          # Model used
    usage: dict         # Token usage information


# ============================================
# 3. Route Definitions
# ============================================

# Root route - Health check
@app.get("/")
async def root():
    """
    Root route for health check.

    FastAPI automatically converts dictionaries to JSON responses.
    """
    return {"message": "LLM Chat API is running!", "status": "healthy"}


# Chat route - Core functionality
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint - Receives prompt, calls LLM, returns result.

    Key points:
    - POST request is suitable for sending data
    - async def makes this an async function
    - response_model automatically validates and serializes the response
    """
    try:
        # Call LLM service (async)
        result = await llm_service.chat(
            prompt=request.prompt,
            model=request.model,
            max_tokens=request.max_tokens
        )
        return ChatResponse(**result)

    except Exception as e:
        # Return HTTP error
        raise HTTPException(status_code=500, detail=str(e))


# Get available models list
@app.get("/models")
async def list_models():
    """Return list of supported models"""
    return {
        "models": [
            "gemini-3-flash-preview",
            "gemma3:12b-it-q4_K_M",
            "deepseek-r1:14b-qwen-distill-q4_K_M",
            "deepseek-r1:32b-qwen-distill-q4_K_M"
        ]
    }


# ============================================
# 4. Start Server
# ============================================
if __name__ == "__main__":
    import uvicorn
    # uvicorn is an ASGI server that supports async
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True  # Development mode: auto-reload on file changes
    )
