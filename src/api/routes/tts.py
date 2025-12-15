"""
Text-to-Speech API Routes
Using edge-tts for high-quality TTS
"""
import asyncio
import tempfile
import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import edge_tts

router = APIRouter()

# Voice mapping for different languages
VOICE_MAP = {
    "vi": {
        "female": "vi-VN-HoaiMyNeural",
        "male": "vi-VN-NamMinhNeural"
    },
    "en": {
        "female": "en-US-JennyNeural",
        "male": "en-US-GuyNeural"
    },
    "ja": {
        "female": "ja-JP-NanamiNeural",
        "male": "ja-JP-KeitaNeural"
    }
}


class TTSRequest(BaseModel):
    text: str
    language: str = "vi"
    voice_gender: str = "female"  # female or male
    rate: str = "+0%"  # Speed adjustment: -50% to +50%


@router.post("/generate")
async def generate_tts(request: TTSRequest):
    """
    Generate TTS audio from text.
    Returns audio file path for download.
    """
    try:
        # Get voice for language
        lang_voices = VOICE_MAP.get(request.language, VOICE_MAP["en"])
        voice = lang_voices.get(request.voice_gender, lang_voices["female"])
        
        # Generate audio
        communicate = edge_tts.Communicate(
            request.text,
            voice,
            rate=request.rate
        )
        
        # Save to temp file
        output_dir = Path(__file__).parent.parent.parent.parent / "output" / "tts"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / f"tts_{hash(request.text)}.mp3"
        
        await communicate.save(str(output_file))
        
        return FileResponse(
            str(output_file),
            media_type="audio/mpeg",
            filename="tts_output.mp3"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stream")
async def stream_tts(request: TTSRequest):
    """
    Stream TTS audio directly without saving to file.
    """
    try:
        # Get voice for language
        lang_voices = VOICE_MAP.get(request.language, VOICE_MAP["en"])
        voice = lang_voices.get(request.voice_gender, lang_voices["female"])
        
        async def audio_generator():
            communicate = edge_tts.Communicate(
                request.text,
                voice,
                rate=request.rate
            )
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    yield chunk["data"]
        
        return StreamingResponse(
            audio_generator(),
            media_type="audio/mpeg"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/voices")
async def list_voices():
    """List available TTS voices."""
    return {
        "voices": VOICE_MAP,
        "supported_languages": list(VOICE_MAP.keys())
    }
