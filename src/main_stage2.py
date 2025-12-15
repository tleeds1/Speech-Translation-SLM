import argparse
import os
import json
import logging
from preprocessing.audio_processor import AudioProcessor
from asr.asr_engine import ASREngine, TextPostProcessor, SentenceChunker

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Stage 1+2: Complete ASR Pipeline")
    parser.add_argument("--input", type=str, help="Path to audio file. If not provided, records from mic.")
    parser.add_argument("--duration", type=int, default=5, help="Recording duration (seconds)")
    parser.add_argument("--lang", type=str, default=None, help="Language code (vi, en, ja)")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")
    parser.add_argument("--save-audio", action="store_true", help="Save processed audio")
    parser.add_argument("--stats", action="store_true", help="Show audio statistics")
    parser.add_argument("--sentence-mode", action="store_true", default=True, 
                        help="Merge chunks into full sentences (default: True)")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ============================
    # STAGE 1: PREPROCESSING
    # ============================
    logger.info("=" * 50)
    logger.info("STAGE 1: AUDIO PREPROCESSING")
    logger.info("=" * 50)
    
    processor = AudioProcessor()
    
    # Load or capture audio
    if args.input:
        logger.info(f"Loading audio from: {args.input}")
        audio = processor.load_audio(args.input)
    else:
        logger.info(f"Recording from microphone ({args.duration}s)...")
        audio = processor.capture_audio(duration=args.duration)
    
    if audio is None:
        logger.error("Failed to get audio input. Exiting.")
        return
    
    # Show original stats
    if args.stats:
        stats = processor.get_audio_stats(audio)
        logger.info(f"Original Audio Stats: {json.dumps(stats, indent=2)}")
    
    # Normalize
    logger.info("Normalizing audio...")
    audio = processor.normalize(audio, target_level_db=-20)
    
    # Denoise
    logger.info("Applying noise reduction...")
    audio = processor.denoise(audio, prop_decrease=0.6, stationary=False)
    
    # Show processed stats
    if args.stats:
        stats = processor.get_audio_stats(audio)
        logger.info(f"Processed Audio Stats: {json.dumps(stats, indent=2)}")
    
    # Save processed audio if requested
    if args.save_audio:
        output_path = os.path.join(args.output_dir, "processed_audio.wav")
        processor.save_audio(audio, output_path)
    
    # ============================
    # STAGE 2: ASR
    # ============================
    logger.info("\n" + "=" * 50)
    logger.info("STAGE 2: AUTOMATIC SPEECH RECOGNITION")
    logger.info("=" * 50)
    
    # Initialize ASR
    asr = ASREngine()
    
    # Show model info
    if args.stats:
        model_info = asr.get_model_info()
        logger.info(f"Model Info: {json.dumps(model_info, indent=2)}")
    
    # Transcribe with metadata
    logger.info(f"Transcribing (Language: {args.lang or 'Auto-detect'})...")
    result = asr.transcribe(audio, language=args.lang, return_metadata=True)
    
    # Post-process text
    text = result["text"]
    post_processor = TextPostProcessor()
    
    if args.lang:
        text = post_processor.remove_filler_words(text, args.lang)
    
    text = post_processor.fix_punctuation(text)
    
    # ============================
    # SENTENCE-BASED CHUNKING
    # ============================
    raw_chunks = result.get("chunks", [])
    
    if args.sentence_mode and raw_chunks:
        logger.info("Merging chunks into full sentences...")
        sentence_chunks = SentenceChunker.merge_chunks_to_sentences(raw_chunks)
        logger.info(f"Merged {len(raw_chunks)} raw chunks into {len(sentence_chunks)} sentences")
        
        # Add context for translation
        sentence_chunks = SentenceChunker.add_sentence_context(sentence_chunks, context_window=1)
    else:
        sentence_chunks = raw_chunks
    
    # ============================
    # RESULTS
    # ============================
    logger.info("\n" + "=" * 50)
    logger.info("TRANSCRIPTION RESULTS")
    logger.info("=" * 50)
    
    print("\n📝 TRANSCRIBED TEXT:")
    print("-" * 50)
    print(text)
    print("-" * 50)
    
    if args.stats:
        print("\n📊 METADATA:")
        print(f"  • Detected Language: {result.get('language', 'N/A')}")
        print(f"  • Inference Time: {result.get('inference_time', 0):.2f}s")
        print(f"  • Model: {result.get('model', 'N/A')}")
        print(f"  • Text Length: {len(text)} characters")
        print(f"  • Raw Chunks: {len(raw_chunks)}")
        print(f"  • Sentence Chunks: {len(sentence_chunks)}")
    
    # Save results to JSON
    output_json = os.path.join(args.output_dir, "transcription_result.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({
            "text": text,
            "metadata": {
                "text": result.get("text", text),
                "language": result.get("language", args.lang),
                "chunks": sentence_chunks,  # Use sentence-based chunks
                "raw_chunks": raw_chunks,   # Keep original for reference
                "inference_time": result.get("inference_time"),
                "model": result.get("model")
            },
            "input_file": args.input or "microphone"
        }, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n✅ Results saved to: {output_json}")
    
    # Save text file
    output_txt = os.path.join(args.output_dir, "transcription.txt")
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(text)
    
    logger.info(f"✅ Text saved to: {output_txt}")

if __name__ == "__main__":
    main()
