"""
Speech Translation SLM - Web API
Stage 4: Output & Integration
"""
import os
import sys
import logging
from pathlib import Path
from contextlib import asynccontextmanager

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from api.routes import translate, tts, websocket_routes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Preload models on startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup for faster first requests."""
    logger.info("🚀 Starting Speech Translation SLM API...")
    
    # Preload ASR Engine
    logger.info("📦 Preloading ASR model (whisper-base)...")
    from asr.asr_engine import ASREngine
    global asr_engine
    asr_engine = ASREngine()
    
    # Preload Translator
    logger.info("📦 Preloading Translation model (Helsinki-NLP)...")
    from translation.slm_translator import SLMTranslator
    global translator
    translator = SLMTranslator()
    
    # Preload Audio Processor
    logger.info("📦 Preloading Audio Processor...")
    from preprocessing.audio_processor import AudioProcessor
    global audio_processor
    audio_processor = AudioProcessor()
    
    # Store in app state for routes to access
    app.state.asr_engine = asr_engine
    app.state.translator = translator
    app.state.audio_processor = audio_processor
    
    logger.info("✅ All models loaded! Ready to accept requests.")
    
    yield
    
    # Cleanup on shutdown
    logger.info("👋 Shutting down Speech Translation SLM API...")


# Create FastAPI app with lifespan
app = FastAPI(
    title="Speech Translation SLM API",
    description="Real-time speech translation with ASR, Translation, and TTS",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(translate.router, prefix="/api/translate", tags=["Translation"])
app.include_router(tts.router, prefix="/api/tts", tags=["TTS"])
app.include_router(websocket_routes.router, tags=["WebSocket"])

# Static files for frontend
frontend_path = Path(__file__).parent.parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

# Output directory for generated files
output_path = Path(__file__).parent.parent.parent / "output"
output_path.mkdir(exist_ok=True)

@app.get("/")
async def root():
    """Serve the frontend."""
    index_file = frontend_path / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "Speech Translation SLM API", "docs": "/docs"}

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "1.0.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

