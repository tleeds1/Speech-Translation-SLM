import argparse
import os
import numpy as np
import soundfile as sf
from preprocessing.audio_processor import AudioProcessor

def main():
    parser = argparse.ArgumentParser(description="Stage 1: Speech Input & Preprocessing")
    parser.add_argument("--input", type=str, help="Path to input audio file (wav, mp3, flac, etc.). If not provided, will record from mic.")
    parser.add_argument("--output", type=str, default="processed_output.wav", help="Path to save processed audio.")
    parser.add_argument("--duration", type=int, default=5, help="Duration to record if using mic.")
    
    args = parser.parse_args()
    
    processor = AudioProcessor()
    
    if args.input:
        print(f"Loading audio from {args.input}...")
        audio = processor.load_audio(args.input)
    else:
        print(f"Capturing audio from microphone for {args.duration} seconds...")
        audio = processor.capture_audio(duration=args.duration)
        
    if audio is None:
        print("Failed to get audio input.")
        return

    print(f"Original Audio Shape: {audio.shape}")
    
    # 1. Normalize
    print("Normalizing (RMS)...")
    audio = processor.normalize(audio)
    
    # 2. Denoise
    print("Denoising (Gentle)...")
    audio = processor.denoise(audio, prop_decrease=0.6) # Less aggressive
    
    # 3. Segment
    print("Segmenting...")
    segments = processor.segment(audio)
    print(f"Found {len(segments)} segments.")
    
    # Save full processed audio
    print(f"Saving processed audio to {args.output}...")
    processor.save_audio(audio, args.output)
    
    # Save segments
    base, ext = os.path.splitext(args.output)
    for i, seg in enumerate(segments):
        seg_path = f"{base}_seg_{i}{ext}"
        processor.save_audio(seg, seg_path)
        print(f"Saved segment {i} to {seg_path}")

    print("Stage 1 processing complete.")

if __name__ == "__main__":
    main()
