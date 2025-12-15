import librosa
import numpy as np
import soundfile as sf
import noisereduce as nr
import pyaudio
import wave
import os
import logging
from typing import Optional, List, Tuple

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioProcessor:
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr
        logger.info(f"AudioProcessor initialized with target_sr={target_sr}")

    def load_audio(self, file_path: str) -> Optional[np.ndarray]:
        """
        Load audio from file path with robust error handling.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Audio array or None if failed
        """
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return None

        try:
            y, sr = librosa.load(file_path, sr=self.target_sr, mono=True)
            logger.info(f"Loaded audio: shape={y.shape}, duration={len(y)/sr:.2f}s")
            
            # Validation: Check for empty or too short audio
            if len(y) < self.target_sr * 0.1:  # Less than 0.1s
                logger.warning("Audio too short (< 0.1s)")
                return None
                
            return y
            
        except Exception as e:
            logger.error(f"Error loading '{file_path}': {e}")
            return None

    def capture_audio(self, duration=5, output_filename="recorded_audio.wav") -> Optional[np.ndarray]:
        """
        Capture audio from microphone with error handling.
        
        Args:
            duration: Recording duration in seconds
            output_filename: Temp file to save recording
            
        Returns:
            Audio array or None if failed
        """
        CHUNK = 1024
        FORMAT = pyaudio.paInt16
        CHANNELS = 1
        RATE = self.target_sr
        
        p = None
        stream = None
        
        try:
            p = pyaudio.PyAudio()
            
            # Check if input device available
            if p.get_default_input_device_info() is None:
                logger.error("No input device found")
                return None

            logger.info(f"Recording for {duration}s...")

            stream = p.open(format=FORMAT,
                            channels=CHANNELS,
                            rate=RATE,
                            input=True,
                            frames_per_buffer=CHUNK)

            frames = []

            for i in range(0, int(RATE / CHUNK * duration)):
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(data)

            logger.info("Recording finished")

            # Save to file
            wf = wave.open(output_filename, 'wb')
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(p.get_sample_size(FORMAT))
            wf.setframerate(RATE)
            wf.writeframes(b''.join(frames))
            wf.close()
            
            return self.load_audio(output_filename)
            
        except Exception as e:
            logger.error(f"Error capturing audio: {e}")
            return None
            
        finally:
            if stream:
                stream.stop_stream()
                stream.close()
            if p:
                p.terminate()

    def normalize(self, audio: np.ndarray, target_level_db=-20) -> np.ndarray:
        """
        Normalize audio with clipping protection.
        
        Args:
            audio: Input audio array
            target_level_db: Target RMS level in dB
            
        Returns:
            Normalized audio
        """
        rms = np.sqrt(np.mean(audio**2))
        
        if rms < 1e-6:  # Essentially silence
            logger.warning("Audio is silent (RMS < 1e-6)")
            return audio
        
        scalar = 10 ** (target_level_db / 20) / rms
        
        # Safety limit
        scalar = np.clip(scalar, 0.1, 10.0)
        
        normalized = audio * scalar
        
        # Clip to prevent distortion
        normalized = np.clip(normalized, -1.0, 1.0)
        
        logger.info(f"Normalized: RMS {rms:.6f} -> scalar {scalar:.2f}x")
        
        return normalized

    def denoise(self, audio: np.ndarray, prop_decrease=0.6, stationary=False) -> np.ndarray:
        """
        Apply noise reduction with validation.
        
        Args:
            audio: Input audio
            prop_decrease: Noise reduction strength (0.0-1.0)
            stationary: Whether noise is stationary
            
        Returns:
            Denoised audio
        """
        try:
            # Check audio length (noisereduce needs sufficient samples)
            if len(audio) < 1024:
                logger.warning("Audio too short for denoising, skipping")
                return audio
                
            denoised = nr.reduce_noise(
                y=audio, 
                sr=self.target_sr, 
                prop_decrease=prop_decrease,
                stationary=stationary
            )
            
            logger.info(f"Denoised with prop_decrease={prop_decrease}")
            return denoised
            
        except Exception as e:
            logger.error(f"Denoising failed: {e}, returning original audio")
            return audio

    def segment(self, audio: np.ndarray, top_db=20, min_duration=0.3) -> List[np.ndarray]:
        """
        Split audio by silence with minimum duration filter.
        
        Args:
            audio: Input audio
            top_db: Silence threshold
            min_duration: Minimum segment duration in seconds
            
        Returns:
            List of audio segments
        """
        intervals = librosa.effects.split(audio, top_db=top_db)
        
        min_samples = int(min_duration * self.target_sr)
        
        segments = []
        for start, end in intervals:
            if end - start >= min_samples:
                segments.append(audio[start:end])
            else:
                logger.debug(f"Segment too short: {(end-start)/self.target_sr:.2f}s, skipped")
        
        logger.info(f"Segmentation: {len(intervals)} intervals -> {len(segments)} valid segments")
        
        return segments if segments else [audio]  # Return full audio if no valid segments

    def save_audio(self, audio: np.ndarray, output_path: str) -> bool:
        """
        Save audio with error handling.
        
        Args:
            audio: Audio array
            output_path: Output file path
            
        Returns:
            True if successful
        """
        try:
            sf.write(output_path, audio, self.target_sr)
            logger.info(f"Saved audio to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save audio: {e}")
            return False

    def get_audio_stats(self, audio: np.ndarray) -> dict:
        """
        Get audio statistics for quality monitoring.
        
        Args:
            audio: Input audio
            
        Returns:
            Dictionary of stats
        """
        return {
            "duration": len(audio) / self.target_sr,
            "sample_rate": self.target_sr,
            "rms": float(np.sqrt(np.mean(audio**2))),
            "peak": float(np.max(np.abs(audio))),
            "zero_crossing_rate": float(np.mean(librosa.zero_crossings(audio)))
        }