#!/usr/bin/env python3
"""
SmolLM-SEDD Web UI
Day 11-12: Simple web interface for text generation demo
"""

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Setup paths
sys.path.append("/home/user/development/diffusion_model")
from models.smollm_sedd_advanced import AdvancedSmolLMSEDD, ByteDancePMAConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model instance
generator_model = None


class GenerationRequest(BaseModel):
    prompt: str
    method: str = "hybrid"  # "hybrid" or "simple"
    max_length: int = 30
    temperature: float = 0.8
    diffusion_steps: int = 10


class GenerationResponse(BaseModel):
    prompt: str
    generated_text: str
    method: str
    generation_time: float
    model_info: Dict


class SmolLMSEDDWebGenerator:
    """Web-based SmolLM-SEDD generator"""

    def __init__(self, checkpoint_path: Optional[str] = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing generator on device: {self.device}")

        # Load model
        logger.info("Loading SmolLM-SEDD model...")
        pma_config = ByteDancePMAConfig()
        self.model = AdvancedSmolLMSEDD(
            model_name="HuggingFaceTB/SmolLM2-135M",
            cache_dir="/fast/huggingface" if os.path.exists("/fast") else None,
            pma_config=pma_config,
        ).to(self.device)

        self.tokenizer = self.model.tokenizer

        # Load checkpoint if available
        self.checkpoint_loaded = False
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load_checkpoint(checkpoint_path)

        self.model.eval()

        # Model info for responses
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        self.model_info = {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": total_params - trainable_params,
            "trainable_ratio": round(100 * trainable_params / total_params, 1),
            "checkpoint_loaded": self.checkpoint_loaded,
            "device": str(self.device),
        }

        logger.info(
            f"Model ready: {trainable_params:,} trainable params out of {total_params:,} total"
        )

    def load_checkpoint(self, checkpoint_path: str):
        """Load trained diffusion head weights"""
        try:
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

            if "model_state_dict" in checkpoint:
                missing, unexpected = self.model.diffusion_head.load_state_dict(
                    checkpoint["model_state_dict"], strict=False
                )
                logger.info(
                    f"Checkpoint loaded! Missing: {len(missing)}, Unexpected: {len(unexpected)}"
                )
                self.checkpoint_loaded = True
            else:
                logger.error("Invalid checkpoint format")
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            logger.warning("Continuing with randomly initialized diffusion head")

    @torch.no_grad()
    def generate_hybrid(
        self, prompt: str, max_length: int = 30, temperature: float = 0.8, diffusion_steps: int = 10
    ) -> str:
        """Hybrid diffusion + autoregressive generation"""

        # Tokenize prompt
        prompt_tokens = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        generated_ids = prompt_tokens.input_ids.clone()

        for step in range(max_length):
            # Get current embeddings
            current_embeddings = self.model.smollm.get_input_embeddings()(generated_ids)
            current_outputs = self.model.smollm.model(inputs_embeds=current_embeddings)
            current_hiddens = current_outputs.last_hidden_state

            # Use last hidden state for next token prediction
            last_hidden = current_hiddens[:, -1:, :]

            # Add light diffusion refinement
            x_t = last_hidden
            for t in range(diffusion_steps, 0, -1):
                t_tensor = torch.full((1,), t - 1, device=x_t.device, dtype=torch.long)

                # Add small amount of noise and denoise
                if t == diffusion_steps:
                    x_t = x_t + 0.05 * torch.randn_like(x_t)

                # Predict and remove noise
                noise_pred = self.model.predict_noise(x_t, t_tensor)
                x_t = x_t - 0.02 * noise_pred  # Small denoising step

            # Use refined hidden state to get next token logits
            refined_logits = self.model.smollm.lm_head(x_t.squeeze(1))

            # Sample next token with temperature
            probs = torch.nn.functional.softmax(refined_logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, 1)

            # Add to sequence
            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            # Stop at EOS or pad token
            if next_token.item() in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]:
                break

        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    @torch.no_grad()
    def generate_simple(self, prompt: str, max_length: int = 30, temperature: float = 0.8) -> str:
        """Simple SmolLM generation for comparison"""
        prompt_tokens = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output = self.model.smollm.generate(
                prompt_tokens.input_ids,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=temperature,
                top_k=50,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        return self.tokenizer.decode(output[0], skip_special_tokens=True)


# FastAPI app
app = FastAPI(title="SmolLM-SEDD Demo", description="Brain Transplant Text Generation Demo")


@app.on_event("startup")
async def startup_event():
    """Initialize the model on startup"""
    global generator_model

    # Try different checkpoint paths
    checkpoint_paths = [
        "/fast/checkpoints/smollm_sedd_demo.pt",
        "./checkpoints/smollm_sedd_demo.pt",
        "../checkpoints/smollm_sedd_demo.pt",
    ]

    checkpoint_path = None
    for path in checkpoint_paths:
        if os.path.exists(path):
            checkpoint_path = path
            break

    generator_model = SmolLMSEDDWebGenerator(checkpoint_path)
    logger.info("Model loaded and ready for requests!")


@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the main HTML interface"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>SmolLM-SEDD Demo</title>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                color: white;
            }
            .container {
                background: rgba(255, 255, 255, 0.1);
                border-radius: 15px;
                padding: 30px;
                backdrop-filter: blur(10px);
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            }
            h1 {
                text-align: center;
                font-size: 2.5em;
                margin-bottom: 10px;
                text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
            }
            .subtitle {
                text-align: center;
                font-size: 1.2em;
                margin-bottom: 30px;
                opacity: 0.9;
            }
            .input-group {
                margin-bottom: 20px;
            }
            label {
                display: block;
                margin-bottom: 5px;
                font-weight: bold;
            }
            input, textarea, select {
                width: 100%;
                padding: 12px;
                border: none;
                border-radius: 8px;
                font-size: 16px;
                background: rgba(255, 255, 255, 0.9);
                color: #333;
            }
            textarea {
                height: 100px;
                resize: vertical;
            }
            .controls {
                display: grid;
                grid-template-columns: 1fr 1fr 1fr;
                gap: 15px;
                margin-bottom: 20px;
            }
            button {
                background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
                color: white;
                border: none;
                padding: 12px 24px;
                border-radius: 8px;
                font-size: 18px;
                cursor: pointer;
                transition: transform 0.2s, box-shadow 0.2s;
                font-weight: bold;
            }
            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
            }
            button:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }
            .results {
                margin-top: 30px;
            }
            .result-card {
                background: rgba(255, 255, 255, 0.1);
                border-radius: 10px;
                padding: 20px;
                margin-bottom: 15px;
                border-left: 4px solid #4ECDC4;
            }
            .result-header {
                font-weight: bold;
                margin-bottom: 10px;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            .result-text {
                background: rgba(0, 0, 0, 0.2);
                padding: 15px;
                border-radius: 5px;
                font-family: 'Courier New', monospace;
                line-height: 1.5;
                white-space: pre-wrap;
            }
            .stats {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
                margin-top: 20px;
            }
            .stat-card {
                background: rgba(255, 255, 255, 0.1);
                padding: 15px;
                border-radius: 8px;
                text-align: center;
            }
            .stat-value {
                font-size: 2em;
                font-weight: bold;
                color: #4ECDC4;
            }
            .stat-label {
                font-size: 0.9em;
                opacity: 0.8;
            }
            .loading {
                text-align: center;
                padding: 20px;
            }
            .spinner {
                border: 4px solid rgba(255, 255, 255, 0.3);
                border-radius: 50%;
                border-top: 4px solid #4ECDC4;
                width: 40px;
                height: 40px;
                animation: spin 1s linear infinite;
                margin: 0 auto 10px;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🧠 SmolLM-SEDD Demo</h1>
            <p class="subtitle">Brain Transplant: Diffusion-Enhanced Text Generation</p>

            <div class="input-group">
                <label for="prompt">Enter your prompt:</label>
                <textarea id="prompt" placeholder="The future of artificial intelligence is..."></textarea>
            </div>

            <div class="controls">
                <div class="input-group">
                    <label for="method">Generation Method:</label>
                    <select id="method">
                        <option value="hybrid">🧠 Hybrid (Diffusion + AR)</option>
                        <option value="simple">📝 Baseline (SmolLM only)</option>
                    </select>
                </div>
                <div class="input-group">
                    <label for="max_length">Max Length:</label>
                    <input type="number" id="max_length" value="30" min="10" max="100">
                </div>
                <div class="input-group">
                    <label for="temperature">Temperature:</label>
                    <input type="number" id="temperature" value="0.8" min="0.1" max="2.0" step="0.1">
                </div>
            </div>

            <button onclick="generateText()">🚀 Generate Text</button>

            <div id="results" class="results"></div>
        </div>

        <script>
            async function generateText() {
                const prompt = document.getElementById('prompt').value.trim();
                if (!prompt) {
                    alert('Please enter a prompt!');
                    return;
                }

                const method = document.getElementById('method').value;
                const maxLength = parseInt(document.getElementById('max_length').value);
                const temperature = parseFloat(document.getElementById('temperature').value);

                const button = document.querySelector('button');
                const resultsDiv = document.getElementById('results');

                button.disabled = true;
                button.textContent = '🔄 Generating...';

                resultsDiv.innerHTML = `
                    <div class="loading">
                        <div class="spinner"></div>
                        <p>Generating text with ${method === 'hybrid' ? 'diffusion guidance' : 'baseline SmolLM'}...</p>
                    </div>
                `;

                try {
                    const response = await fetch('/generate', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            prompt: prompt,
                            method: method,
                            max_length: maxLength,
                            temperature: temperature,
                            diffusion_steps: 10
                        })
                    });

                    if (!response.ok) {
                        throw new Error(`HTTP error! status: ${response.status}`);
                    }

                    const result = await response.json();
                    displayResult(result);

                } catch (error) {
                    resultsDiv.innerHTML = `
                        <div class="result-card">
                            <div class="result-header">❌ Error</div>
                            <div class="result-text">Failed to generate text: ${error.message}</div>
                        </div>
                    `;
                } finally {
                    button.disabled = false;
                    button.textContent = '🚀 Generate Text';
                }
            }

            function displayResult(result) {
                const resultsDiv = document.getElementById('results');
                const methodIcon = result.method === 'hybrid' ? '🧠' : '📝';
                const methodName = result.method === 'hybrid' ? 'Hybrid (Diffusion + AR)' : 'Baseline (SmolLM)';

                resultsDiv.innerHTML = `
                    <div class="result-card">
                        <div class="result-header">
                            <span>${methodIcon} ${methodName}</span>
                            <span>⏱️ ${result.generation_time.toFixed(2)}s</span>
                        </div>
                        <div class="result-text">${result.generated_text}</div>
                    </div>

                    <div class="stats">
                        <div class="stat-card">
                            <div class="stat-value">${(result.model_info.trainable_parameters / 1000000).toFixed(1)}M</div>
                            <div class="stat-label">Trainable Params</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">${result.model_info.trainable_ratio}%</div>
                            <div class="stat-label">Trainable Ratio</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">${result.model_info.checkpoint_loaded ? '✅' : '❌'}</div>
                            <div class="stat-label">Checkpoint</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">${result.model_info.device}</div>
                            <div class="stat-label">Device</div>
                        </div>
                    </div>
                `;
            }

            // Example prompts
            const examples = [
                "The future of artificial intelligence is",
                "In a world where machines can think,",
                "Scientists discovered that diffusion models",
                "The key to understanding language is",
                "Researchers at ByteDance found that"
            ];

            document.addEventListener('DOMContentLoaded', function() {
                const promptTextarea = document.getElementById('prompt');
                promptTextarea.placeholder = examples[Math.floor(Math.random() * examples.length)];
            });
        </script>
    </body>
    </html>
    """
    return html_content


@app.post("/generate", response_model=GenerationResponse)
async def generate_text(request: GenerationRequest):
    """Generate text using the specified method"""
    if generator_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        import time

        start_time = time.time()

        if request.method == "hybrid":
            generated_text = generator_model.generate_hybrid(
                request.prompt,
                max_length=request.max_length,
                temperature=request.temperature,
                diffusion_steps=request.diffusion_steps,
            )
        elif request.method == "simple":
            generated_text = generator_model.generate_simple(
                request.prompt, max_length=request.max_length, temperature=request.temperature
            )
        else:
            raise HTTPException(status_code=400, detail="Invalid method. Use 'hybrid' or 'simple'")

        generation_time = time.time() - start_time

        return GenerationResponse(
            prompt=request.prompt,
            generated_text=generated_text,
            method=request.method,
            generation_time=generation_time,
            model_info=generator_model.model_info,
        )

    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": generator_model is not None,
        "device": str(generator_model.device) if generator_model else "unknown",
    }


@app.get("/model-info")
async def model_info():
    """Get model information"""
    if generator_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return generator_model.model_info


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
