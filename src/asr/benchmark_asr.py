"""
Benchmark script to evaluate ASR quality and performance.
"""

import time
import json
import logging
from typing import List, Dict
from pathlib import Path
from jiwer import wer, cer  # pip install jiwer

from preprocessing.audio_processor import AudioProcessor
from asr.asr_engine import ASREngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ASRBenchmark:
    def __init__(self):
        self.processor = AudioProcessor()
        self.asr = ASREngine()
        
    def evaluate_file(self, audio_path: str, reference_text: str, language: str = None) -> Dict:
        """
        Evaluate a single audio file.
        
        Args:
            audio_path: Path to audio file
            reference_text: Ground truth transcription
            language: Language code
            
        Returns:
            Dictionary with metrics
        """
        logger.info(f"Evaluating: {audio_path}")
        
        # Stage 1: Preprocessing
        audio = self.processor.load_audio(audio_path)
        
        if audio is None:
            return {"error": "Failed to load audio"}
        
        audio = self.processor.normalize(audio)
        audio = self.processor.denoise(audio, prop_decrease=0.6)
        
        # Stage 2: ASR
        start_time = time.time()
        result = self.asr.transcribe(audio, language=language, return_metadata=True)
        inference_time = time.time() - start_time
        
        hypothesis = result["text"].lower().strip()
        reference = reference_text.lower().strip()
        
        # Calculate metrics
        word_error_rate = wer(reference, hypothesis)
        char_error_rate = cer(reference, hypothesis)
        
        # Audio metrics
        audio_stats = self.processor.get_audio_stats(audio)
        
        return {
            "audio_file": audio_path,
            "reference": reference,
            "hypothesis": hypothesis,
            "wer": word_error_rate,
            "cer": char_error_rate,
            "inference_time": inference_time,
            "audio_duration": audio_stats["duration"],
            "real_time_factor": inference_time / audio_stats["duration"],
            "detected_language": result.get("language", "N/A")
        }
    
    def evaluate_dataset(self, test_data: List[Dict], language: str = None) -> Dict:
        """
        Evaluate entire dataset.
        
        Args:
            test_data: List of {"audio_path": ..., "reference": ...}
            language: Language code
            
        Returns:
            Aggregated metrics
        """
        results = []
        
        for item in test_data:
            result = self.evaluate_file(
                item["audio_path"], 
                item["reference"], 
                language
            )
            results.append(result)
        
        # Aggregate metrics
        avg_wer = sum(r["wer"] for r in results if "wer" in r) / len(results)
        avg_cer = sum(r["cer"] for r in results if "cer" in r) / len(results)
        avg_rtf = sum(r["real_time_factor"] for r in results if "real_time_factor" in r) / len(results)
        
        return {
            "results": results,
            "summary": {
                "total_samples": len(results),
                "avg_wer": avg_wer,
                "avg_cer": avg_cer,
                "avg_real_time_factor": avg_rtf,
                "language": language
            }
        }


def main():
    """
    Example usage with test data.
    """
    # Example test data (replace with your actual test set)
    test_data = [
        {
            "audio_path": "test_audio/vi_sample1.wav",
            "reference": "xin chào tôi là trợ lý ảo"
        },
        {
            "audio_path": "test_audio/vi_sample2.wav", 
            "reference": "hôm nay thời tiết thế nào"
        }
    ]
    
    benchmark = ASRBenchmark()
    
    logger.info("Starting benchmark...")
    
    results = benchmark.evaluate_dataset(test_data, language="vi")
    
    # Print summary
    logger.info("\n" + "=" * 50)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 50)
    
    summary = results["summary"]
    print(f"\n📊 Summary Statistics:")
    print(f"  • Total Samples: {summary['total_samples']}")
    print(f"  • Average WER: {summary['avg_wer']:.2%}")
    print(f"  • Average CER: {summary['avg_cer']:.2%}")
    print(f"  • Real-Time Factor: {summary['avg_real_time_factor']:.2f}x")
    print(f"  • Language: {summary['language']}")
    
    # Save results
    output_file = "benchmark_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n✅ Full results saved to: {output_file}")


if __name__ == "__main__":
    main()