"""
Translation API Routes
- Text translation
- Audio file translation
- SRT file translation
"""
import os
import json
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

from preprocessing.audio_processor import AudioProcessor
from asr.asr_engine import ASREngine, TextPostProcessor, SentenceChunker
from translation.slm_translator import SLMTranslator
from api.utils.srt_handler import SRTHandler

router = APIRouter()

# Global instances (lazy loading)
_asr_engine = None
_translator = None
_audio_processor = None

def get_asr_engine():
    global _asr_engine
    if _asr_engine is None:
        _asr_engine = ASREngine()
    return _asr_engine

def get_translator():
    global _translator
    if _translator is None:
        _translator = SLMTranslator()
    return _translator

def get_audio_processor():
    global _audio_processor
    if _audio_processor is None:
        _audio_processor = AudioProcessor()
    return _audio_processor


class TextTranslateRequest(BaseModel):
    text: str
    src_lang: str = "en"
    trg_lang: str = "vi"


class TranslateResponse(BaseModel):
    original_text: str
    translated_text: str
    src_lang: str
    trg_lang: str


@router.post("/text", response_model=TranslateResponse)
async def translate_text(request: TextTranslateRequest):
    """Translate text directly."""
    try:
        translator = get_translator()
        translated = translator.translate(request.text, request.src_lang, request.trg_lang)
        
        return TranslateResponse(
            original_text=request.text,
            translated_text=translated,
            src_lang=request.src_lang,
            trg_lang=request.trg_lang
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/file")
async def translate_audio_file(
    file: UploadFile = File(...),
    src_lang: str = Form("en"),
    trg_lang: str = Form("vi"),
    generate_srt: bool = Form(False)
):
    """
    Translate an audio file.
    Returns transcription + translation with timestamps.
    """
    try:
        # Save uploaded file temporarily
        suffix = Path(file.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        try:
            # Stage 1: Preprocessing
            processor = get_audio_processor()
            audio = processor.load_audio(tmp_path)
            
            if audio is None:
                raise HTTPException(status_code=400, detail="Failed to load audio file")
            
            audio = processor.normalize(audio)
            audio = processor.denoise(audio, prop_decrease=0.6)
            
            # Stage 2: ASR
            asr = get_asr_engine()
            result = asr.transcribe(audio, language=src_lang, return_metadata=True)
            
            # Merge chunks to sentences
            raw_chunks = result.get("chunks", [])
            sentence_chunks = SentenceChunker.merge_chunks_to_sentences(raw_chunks)
            sentence_chunks = SentenceChunker.add_sentence_context(sentence_chunks, context_window=1)
            
            # Stage 3: Translation
            translator = get_translator()
            translated_chunks = []
            
            for chunk in sentence_chunks:
                original_text = chunk.get("text", "").strip()
                if original_text:
                    translated_text = translator.translate(original_text, src_lang, trg_lang)
                else:
                    translated_text = ""
                
                translated_chunks.append({
                    "timestamp": chunk.get("timestamp", [0, 0]),
                    "original_text": original_text,
                    "translated_text": translated_text
                })
            
            # Build full translated text by concatenating chunks
            # (Don't translate full text directly - it exceeds model's token limit)
            full_text = result.get("text", "")
            full_translated = " ".join([c["translated_text"] for c in translated_chunks if c["translated_text"]])
            
            response_data = {
                "original_text": full_text,
                "translated_text": full_translated,
                "src_lang": src_lang,
                "trg_lang": trg_lang,
                "chunks": translated_chunks,
                "inference_time": result.get("inference_time")
            }
            
            # Generate SRT if requested
            if generate_srt:
                srt_content = SRTHandler.chunks_to_srt(translated_chunks, use_translated=True)
                response_data["srt"] = srt_content
            
            return JSONResponse(content=response_data)
            
        finally:
            # Cleanup temp file
            os.unlink(tmp_path)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/srt")
async def translate_srt_file(
    file: UploadFile = File(...),
    src_lang: str = Form("en"),
    trg_lang: str = Form("vi")
):
    """
    Translate an SRT subtitle file.
    Returns translated SRT content.
    """
    try:
        content = await file.read()
        srt_text = content.decode("utf-8")
        
        # Parse SRT
        entries = SRTHandler.parse_srt(srt_text)
        
        if not entries:
            raise HTTPException(status_code=400, detail="Failed to parse SRT file")
        
        # Translate each entry
        translator = get_translator()
        
        for entry in entries:
            if entry["text"]:
                entry["translated_text"] = translator.translate(entry["text"], src_lang, trg_lang)
            else:
                entry["translated_text"] = ""
        
        # Generate translated SRT
        translated_srt = SRTHandler.entries_to_srt(entries, use_translated=True)
        
        return JSONResponse(content={
            "original_entries": len(entries),
            "srt_content": translated_srt,
            "src_lang": src_lang,
            "trg_lang": trg_lang
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
