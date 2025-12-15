import torch
import logging
import time
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from typing import Optional, Dict, Union

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ASREngine:
    def __init__(self, model_name="openai/whisper-base", device=None):
        """
        Initialize ASR Engine with Whisper model.
        
        Args:
            model_name: HuggingFace model identifier
            device: Target device (cuda/cpu)
        """
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Initializing ASR Engine on {self.device} with {model_name}")
        
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model_name = model_name

        try:
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_name, 
                torch_dtype=self.torch_dtype, 
                low_cpu_mem_usage=True, 
                use_safetensors=True
            )
            self.model.to(self.device)

            self.processor = AutoProcessor.from_pretrained(model_name)

            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model,
                tokenizer=self.processor.tokenizer,
                feature_extractor=self.processor.feature_extractor,
                max_new_tokens=128,
                chunk_length_s=30,
                batch_size=16,
                return_timestamps=True,
                torch_dtype=self.torch_dtype,
                device=self.device,
            )
            
            logger.info("ASR Engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize ASR: {e}")
            raise

    def transcribe(self, 
                   audio_input: Union[str, np.ndarray], 
                   language: Optional[str] = None,
                   return_metadata: bool = False) -> Union[str, Dict]:
        """
        Transcribe audio with enhanced error handling and metadata.
        
        Args:
            audio_input: Audio file path or numpy array
            language: Language code (vi, en, ja, etc.)
            return_metadata: If True, return dict with text + metadata
            
        Returns:
            Transcribed text or dict with metadata
        """
        start_time = time.time()
        
        try:
            # Prepare generation kwargs
            generate_kwargs = {}
            if language:
                generate_kwargs["language"] = language
                logger.info(f"Language hint: {language}")
            
            # Handle numpy array input
            if isinstance(audio_input, np.ndarray):
                # Whisper expects dict format for array input
                audio_input = {"array": audio_input, "sampling_rate": 16000}
            
            # Transcribe
            result = self.pipe(audio_input, generate_kwargs=generate_kwargs)
            
            inference_time = time.time() - start_time
            
            # Extract text
            text = result["text"].strip()
            
            # Post-processing: Remove excessive whitespace
            text = " ".join(text.split())
            
            logger.info(f"Transcription completed in {inference_time:.2f}s")
            logger.info(f"Text length: {len(text)} chars")
            
            if return_metadata:
                return {
                    "text": text,
                    "language": result.get("language", language),
                    "chunks": result.get("chunks", []),
                    "inference_time": inference_time,
                    "model": self.model_name
                }
            
            return text
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            
            if return_metadata:
                return {
                    "text": "",
                    "error": str(e),
                    "inference_time": time.time() - start_time
                }
            return ""

    def batch_transcribe(self, 
                         audio_list: list, 
                         language: Optional[str] = None) -> list:
        """
        Transcribe multiple audio files/arrays in batch.
        
        Args:
            audio_list: List of audio paths or arrays
            language: Optional language hint
            
        Returns:
            List of transcribed texts
        """
        results = []
        
        logger.info(f"Batch transcribing {len(audio_list)} audio files")
        
        for idx, audio in enumerate(audio_list):
            logger.info(f"Processing {idx+1}/{len(audio_list)}")
            text = self.transcribe(audio, language=language)
            results.append(text)
        
        return results

    def get_model_info(self) -> dict:
        """
        Get model information for debugging.
        
        Returns:
            Dictionary with model details
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "dtype": str(self.torch_dtype),
            "cuda_available": torch.cuda.is_available(),
            "model_size_mb": sum(p.numel() * p.element_size() 
                                for p in self.model.parameters()) / 1024 / 1024
        }


class TextPostProcessor:
    """
    Post-process ASR output for better translation quality.
    """
    
    @staticmethod
    def normalize_vietnamese(text: str) -> str:
        """
        Normalize Vietnamese text (tone marks, etc.)
        """
        # Add Vietnamese-specific normalization here if needed
        # For now, just basic cleaning
        return text.strip()
    
    @staticmethod
    def remove_filler_words(text: str, language: str = "vi") -> str:
        """
        Remove filler words common in speech.
        """
        filler_words = {
            "vi": ["à", "ờ", "ừ", "ờm", "hmm"],
            "en": ["um", "uh", "like", "you know"],
            "ja": ["えっと", "あの", "ええ"]
        }
        
        words = text.split()
        
        if language in filler_words:
            words = [w for w in words if w.lower() not in filler_words[language]]
        
        return " ".join(words)
    
    @staticmethod
    def fix_punctuation(text: str) -> str:
        """
        Fix common punctuation issues from ASR.
        """
        # Remove spaces before punctuation
        text = text.replace(" .", ".")
        text = text.replace(" ,", ",")
        text = text.replace(" ?", "?")
        text = text.replace(" !", "!")
        
        # Ensure space after punctuation
        for punct in [".", ",", "?", "!"]:
            text = text.replace(punct, punct + " ")
        
        # Clean up multiple spaces
        text = " ".join(text.split())
        
        return text.strip()


class SentenceChunker:
    """
    Merge Whisper timestamp chunks into full sentences.
    This improves translation quality by providing complete context.
    Also corrects timestamps affected by music/junk sounds.
    """
    
    # Sentence-ending punctuation
    SENTENCE_ENDINGS = {'.', '!', '?'}
    
    # Average speech rate in characters per second (for timestamp estimation)
    # English: ~14-16 chars/sec, Vietnamese: ~12-14 chars/sec
    AVG_CHARS_PER_SECOND = 15.0
    
    # Maximum reasonable duration for a sentence (seconds)
    MAX_SENTENCE_DURATION = 15.0
    
    @staticmethod
    def estimate_speech_duration(text: str, chars_per_second: float = 15.0) -> float:
        """
        Estimate how long it takes to speak the given text.
        
        Args:
            text: The text to estimate duration for
            chars_per_second: Average speaking rate
            
        Returns:
            Estimated duration in seconds
        """
        if not text:
            return 0.0
        # Count characters (excluding extra spaces)
        clean_text = " ".join(text.split())
        return len(clean_text) / chars_per_second
    
    @staticmethod
    def merge_chunks_to_sentences(chunks: list, fix_timestamps: bool = True) -> list:
        """
        Merge timestamp-based chunks into sentence-based chunks.
        
        Args:
            chunks: List of dicts with 'text' and 'timestamp' keys
            fix_timestamps: If True, correct timestamps based on speech rate
            
        Returns:
            List of sentence chunks with merged timestamps
        """
        if not chunks:
            return []
        
        sentences = []
        current_sentence = {
            "text": "",
            "timestamp": [chunks[0]["timestamp"][0], 0]  # [start, end]
        }
        
        for chunk in chunks:
            text = chunk.get("text", "").strip()
            timestamp = chunk.get("timestamp", [0, 0])
            
            if not text:
                continue
            
            # Append text to current sentence
            if current_sentence["text"]:
                current_sentence["text"] += " " + text
            else:
                current_sentence["text"] = text
                current_sentence["timestamp"][0] = timestamp[0]
            
            # Update end timestamp
            current_sentence["timestamp"][1] = timestamp[1]
            
            # Check if sentence ends
            if text and text[-1] in SentenceChunker.SENTENCE_ENDINGS:
                # Clean up the sentence
                current_sentence["text"] = current_sentence["text"].strip()
                current_sentence["text"] = " ".join(current_sentence["text"].split())
                
                sentences.append(current_sentence.copy())
                
                # Reset for next sentence
                current_sentence = {
                    "text": "",
                    "timestamp": [timestamp[1], 0]
                }
        
        # Don't forget the last sentence if it doesn't end with punctuation
        if current_sentence["text"].strip():
            current_sentence["text"] = current_sentence["text"].strip()
            sentences.append(current_sentence)
        
        # Fix timestamps if enabled
        if fix_timestamps and sentences:
            sentences = SentenceChunker.fix_sentence_timestamps(sentences)
        
        return sentences
    
    @staticmethod
    def fix_sentence_timestamps(sentences: list) -> list:
        """
        Fix timestamps that are affected by music/junk sounds.
        Uses speech rate estimation to correct unrealistic durations.
        
        For example, if a sentence "Hello world" has timestamp [0.0, 30.0],
        but the estimated speech duration is only 1 second, we adjust the
        start time to be closer to the end (e.g., [29.0, 30.0]).
        """
        if not sentences:
            return sentences
        
        fixed_sentences = []
        
        for i, sentence in enumerate(sentences):
            text = sentence.get("text", "")
            timestamp = sentence.get("timestamp", [0, 0])
            start_time = timestamp[0] if timestamp[0] else 0
            end_time = timestamp[1] if timestamp[1] else start_time
            
            # Calculate actual duration and estimated speech duration
            actual_duration = end_time - start_time
            estimated_duration = SentenceChunker.estimate_speech_duration(text)
            
            # Add some buffer for pauses (1.5x estimated)
            estimated_with_buffer = estimated_duration * 1.5
            
            # Check if actual duration is unrealistically long
            if actual_duration > SentenceChunker.MAX_SENTENCE_DURATION and actual_duration > estimated_with_buffer * 2:
                # The start time is likely wrong (music/junk at beginning)
                # Adjust start time to be closer to end
                new_start = max(start_time, end_time - estimated_with_buffer)
                
                # Make sure we don't overlap with previous sentence
                if fixed_sentences:
                    prev_end = fixed_sentences[-1]["timestamp"][1]
                    new_start = max(new_start, prev_end)
                
                timestamp = [new_start, end_time]
            
            fixed_sentences.append({
                **sentence,
                "timestamp": timestamp,
                "duration_fixed": actual_duration != (timestamp[1] - timestamp[0])
            })
        
        return fixed_sentences
    
    @staticmethod
    def add_sentence_context(sentences: list, context_window: int = 1) -> list:
        """
        Add context from neighboring sentences for better translation.
        
        Args:
            sentences: List of sentence chunks
            context_window: Number of sentences before/after to include as context
            
        Returns:
            List of sentences with 'context_before' and 'context_after' fields
        """
        result = []
        
        for i, sentence in enumerate(sentences):
            # Get context before
            context_before = []
            for j in range(max(0, i - context_window), i):
                context_before.append(sentences[j]["text"])
            
            # Get context after
            context_after = []
            for j in range(i + 1, min(len(sentences), i + context_window + 1)):
                context_after.append(sentences[j]["text"])
            
            result.append({
                **sentence,
                "context_before": " ".join(context_before),
                "context_after": " ".join(context_after)
            })
        
        return result
