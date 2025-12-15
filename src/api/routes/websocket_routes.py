"""
WebSocket Routes for Real-time Translation
Handles audio streaming from browser, ASR, and translation in real-time.

Uses preloaded models from app.state for faster processing.
"""
import asyncio
import json
import tempfile
import os
import logging
import numpy as np
from typing import Optional
from pathlib import Path

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
import librosa

router = APIRouter()
logger = logging.getLogger(__name__)


def get_models_from_app(request_or_websocket):
    """Get preloaded models from app state."""
    app = request_or_websocket.app
    return (
        getattr(app.state, 'asr_engine', None),
        getattr(app.state, 'translator', None),
        getattr(app.state, 'audio_processor', None)
    )


@router.post("/realtime/chunk")
async def process_audio_chunk(
    request: Request,
    audio: UploadFile = File(...),
    src_lang: str = Form("en"),
    trg_lang: str = Form("vi")
):
    """
    Process a single audio chunk for real-time translation.
    Expects webm/wav audio file.
    Returns transcription and translation.
    """
    try:
        # Get preloaded models
        asr_engine, translator, audio_processor = get_models_from_app(request)
        
        if not all([asr_engine, translator, audio_processor]):
            return JSONResponse(
                status_code=503,
                content={"type": "error", "error": "Models not yet loaded. Please wait..."}
            )
        
        # Save uploaded audio to temp file
        content = await audio.read()
        suffix = Path(audio.filename).suffix if audio.filename else ".webm"
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        
        try:
            # Load and convert audio
            audio_data, sr = librosa.load(tmp_path, sr=16000, mono=True)
            
            if len(audio_data) < 1600:  # Less than 0.1 second
                return JSONResponse(content={
                    "type": "empty",
                    "original_text": "",
                    "translated_text": ""
                })
            
            # Normalize
            audio_data = audio_processor.normalize(audio_data)
            
            # ASR
            text = asr_engine.transcribe(audio_data, language=src_lang, return_metadata=False)
            
            if not text or not text.strip():
                return JSONResponse(content={
                    "type": "empty",
                    "original_text": "",
                    "translated_text": ""
                })
            
            # Translation
            translated = translator.translate(text, src_lang, trg_lang)
            
            logger.info(f"✅ Chunk processed: '{text[:50]}...' -> '{translated[:50]}...'")
            
            return JSONResponse(content={
                "type": "result",
                "original_text": text,
                "translated_text": translated,
                "src_lang": src_lang,
                "trg_lang": trg_lang
            })
            
        finally:
            os.unlink(tmp_path)
            
    except Exception as e:
        logger.error(f"Error processing chunk: {e}")
        return JSONResponse(
            status_code=500,
            content={"type": "error", "error": str(e)}
        )


class RealtimeTranslator:
    """Handles real-time translation session via WebSocket."""
    
    def __init__(self, websocket: WebSocket, src_lang: str = "en", trg_lang: str = "vi"):
        self.websocket = websocket
        self.src_lang = src_lang
        self.trg_lang = trg_lang
        self.sample_rate = 16000
        
        # Get preloaded models
        self.asr_engine, self.translator, self.audio_processor = get_models_from_app(websocket)
        
    async def process_webm_chunk(self, webm_data: bytes) -> Optional[dict]:
        """
        Process incoming webm audio chunk.
        Saves to temp file and converts using librosa.
        """
        if not all([self.asr_engine, self.translator, self.audio_processor]):
            return {"type": "error", "error": "Models not loaded yet"}
            
        try:
            # Save webm to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
                tmp.write(webm_data)
                tmp_path = tmp.name
            
            try:
                # Load and convert to numpy
                audio, sr = librosa.load(tmp_path, sr=self.sample_rate, mono=True)
                
                if len(audio) < 1600:  # Less than 0.1 second
                    return None
                
                # Process
                return await self._process_chunk(audio)
                
            finally:
                os.unlink(tmp_path)
                
        except Exception as e:
            logger.error(f"Error in process_webm_chunk: {e}")
            return {"type": "error", "error": str(e)}
    
    async def _process_chunk(self, audio: np.ndarray) -> dict:
        """Process a single audio chunk through the pipeline."""
        try:
            # Stage 1: Preprocessing
            audio = self.audio_processor.normalize(audio)
            
            # Stage 2: ASR
            result = self.asr_engine.transcribe(audio, language=self.src_lang, return_metadata=False)
            
            if not result or not result.strip():
                return {"type": "partial", "original_text": "", "translated_text": ""}
            
            # Stage 3: Translation
            translated = self.translator.translate(result, self.src_lang, self.trg_lang)
            
            logger.info(f"✅ WS Chunk: '{result[:30]}...' -> '{translated[:30]}...'")
            
            return {
                "type": "result",
                "original_text": result,
                "translated_text": translated,
                "src_lang": self.src_lang,
                "trg_lang": self.trg_lang
            }
            
        except Exception as e:
            logger.error(f"Error in _process_chunk: {e}")
            return {"type": "error", "error": str(e)}


@router.websocket("/ws/realtime")
async def websocket_realtime(websocket: WebSocket):
    """
    WebSocket endpoint for real-time translation.
    
    Client sends:
    - {"type": "config", "src_lang": "en", "trg_lang": "vi"}
    - Binary audio data (webm chunks from MediaRecorder)
    - {"type": "stop"}
    
    Server sends:
    - {"type": "result", "original_text": "...", "translated_text": "..."}
    - {"type": "error", "error": "..."}
    """
    await websocket.accept()
    
    translator = RealtimeTranslator(websocket)
    
    try:
        while True:
            # Receive message
            message = await websocket.receive()
            
            if "text" in message:
                # JSON control message
                data = json.loads(message["text"])
                
                if data.get("type") == "config":
                    translator.src_lang = data.get("src_lang", "en")
                    translator.trg_lang = data.get("trg_lang", "vi")
                    logger.info(f"📝 Config: {translator.src_lang} -> {translator.trg_lang}")
                    await websocket.send_json({"type": "config_ok"})
                    
                elif data.get("type") == "stop":
                    logger.info("⏹️ Stop received")
                    await websocket.send_json({"type": "stopped"})
                    break
                    
            elif "bytes" in message:
                # Binary audio data (webm chunk)
                audio_data = message["bytes"]
                logger.info(f"🎤 Received audio chunk: {len(audio_data)} bytes")
                
                result = await translator.process_webm_chunk(audio_data)
                
                if result:
                    await websocket.send_json(result)
                    
    except WebSocketDisconnect:
        logger.info("🔌 WebSocket disconnected")
    except Exception as e:
        logger.error(f"❌ WebSocket error: {e}")
        try:
            await websocket.send_json({"type": "error", "error": str(e)})
        except:
            pass
