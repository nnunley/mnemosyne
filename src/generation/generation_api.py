"""
FastAPI-based Generation API for SEDD
Provides REST endpoints for text and conversation generation
"""

from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# TODO: Uncomment when implementing actual model loading
# from pathlib import Path
# import torch
# import yaml
# from .text_generation import ConversationGenerator, GenerationConfig, SEDDTextGenerator

app = FastAPI(title="SEDD Generation API", version="1.0.0")

# Global model and generator instances
model = None
sampler = None
generator = None
conversation_generator = None


# Request/Response models
class GenerateRequest(BaseModel):
    """Request model for text generation endpoint."""

    prompt: str
    max_length: int = Field(default=512, ge=1, le=2048)
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    num_return_sequences: int = Field(default=1, ge=1, le=10)
    diffusion_steps: int = Field(default=100, ge=10, le=1000)


class GenerateResponse(BaseModel):
    """Response model for text generation endpoint."""

    generated_text: List[str]
    prompt: str
    config: Dict


class ChatMessage(BaseModel):
    """Model for individual chat messages."""

    role: str = Field(description="Role: user, assistant, or system")
    content: str


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    messages: List[ChatMessage]
    system_prompt: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.1, le=2.0)
    max_length: int = Field(default=512, ge=1, le=2048)


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    response: str
    conversation_id: Optional[str] = None


class InfillRequest(BaseModel):
    """Request model for infill/fill-in-the-middle endpoint."""

    text: str = Field(description="Text with [MASK] token to fill")
    temperature: float = Field(default=0.7, ge=0.1, le=2.0)
    diffusion_steps: int = Field(default=100, ge=10, le=1000)


class InfillResponse(BaseModel):
    """Response model for infill/fill-in-the-middle endpoint."""

    completed_text: str
    masked_positions: List[int]


@app.on_event("startup")
async def load_model():
    """Load SEDD model and generators on application startup.

    Initializes global model, sampler, and generator instances that will be
    used by all API endpoints. Currently placeholder implementation.
    """
    global model, sampler, generator, conversation_generator

    # TODO: Load actual trained model
    # For now, this is a placeholder
    print("Loading SEDD model...")

    # Load from checkpoint
    # checkpoint_path = Path("checkpoints/sedd_phase1/best_model.pt")
    # model, sampler = load_sedd_checkpoint(checkpoint_path)

    # Initialize generators
    # generator = SEDDTextGenerator(model, sampler)
    # conversation_generator = ConversationGenerator(model, sampler)

    print("Model loaded and ready!")


@app.get("/")
async def root():
    """API root endpoint with service information.

    Returns:
        Dictionary with API information and available endpoints.
    """
    return {
        "message": "SEDD Generation API",
        "endpoints": {
            "generate": "/generate",
            "chat": "/chat",
            "infill": "/infill",
            "health": "/health",
        },
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """Generate text from a prompt"""
    if generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    config = GenerationConfig(
        max_length=request.max_length,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        num_return_sequences=request.num_return_sequences,
        diffusion_steps=request.diffusion_steps,
    )

    try:
        # Generate text
        if request.num_return_sequences > 1:
            prompts = [request.prompt] * request.num_return_sequences
            generated = generator.generate(prompts, config)
        else:
            generated = [generator.generate(request.prompt, config)]

        return GenerateResponse(
            generated_text=generated, prompt=request.prompt, config=config.__dict__
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat_completion(request: ChatRequest):
    """Generate chat response"""
    if conversation_generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Convert messages
    messages = [msg.dict() for msg in request.messages]

    config = GenerationConfig(temperature=request.temperature, max_length=request.max_length)

    try:
        response = conversation_generator.chat(messages, config, request.system_prompt)

        return ChatResponse(response=response)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/infill", response_model=InfillResponse)
async def infill_text(request: InfillRequest):
    """Fill in masked tokens in text"""
    if generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if "[MASK]" not in request.text:
        raise HTTPException(status_code=400, detail="Text must contain [MASK] token")

    config = GenerationConfig(
        temperature=request.temperature, diffusion_steps=request.diffusion_steps
    )

    try:
        completed = generator.complete(request.text, config=config)

        # Find mask positions
        mask_positions = []
        pos = request.text.find("[MASK]")
        while pos != -1:
            mask_positions.append(pos)
            pos = request.text.find("[MASK]", pos + 1)

        return InfillResponse(completed_text=completed, masked_positions=mask_positions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Conversation management endpoints
conversations = {}


@app.post("/conversation/start")
async def start_conversation(system_prompt: Optional[str] = None):
    """Start a new conversation"""
    if conversation_generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    import uuid

    conv_id = str(uuid.uuid4())

    # Create new conversation instance
    conv = ConversationGenerator(
        conversation_generator.model,
        conversation_generator.sampler,
        conversation_generator.tokenizer,
    )

    if system_prompt:
        conv.set_system_prompt(system_prompt)

    conversations[conv_id] = conv

    return {"conversation_id": conv_id, "status": "started"}


@app.post("/conversation/{conversation_id}/message")
async def send_message(conversation_id: str, message: str):
    """Send a message in a conversation"""
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = conversations[conversation_id]

    try:
        response = conv.generate_response(message)
        return {"response": response, "conversation_id": conversation_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/conversation/{conversation_id}/history")
async def get_conversation_history(conversation_id: str):
    """Get conversation history"""
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = conversations[conversation_id]
    return {
        "conversation_id": conversation_id,
        "history": conv.conversation_history,
        "system_prompt": conv.system_prompt,
    }


@app.delete("/conversation/{conversation_id}")
async def end_conversation(conversation_id: str):
    """End a conversation"""
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")

    del conversations[conversation_id]
    return {"status": "ended", "conversation_id": conversation_id}


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the API server"""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
