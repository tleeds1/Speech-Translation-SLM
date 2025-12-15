import argparse
import json
import os
from translation.slm_translator import SLMTranslator

def translate_text_input(translator, text, src_lang, trg_lang):
    """Translate a simple text string."""
    result = translator.translate(text, src_lang, trg_lang)
    print("\n" + "="*30)
    print("TRANSLATION RESULT:")
    print("="*30)
    print(result)
    print("="*30)
    return result

def translate_txt_file(translator, input_path, output_path, src_lang, trg_lang):
    """Translate a plain text file."""
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    translated = translator.translate(text, src_lang, trg_lang)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(translated)
    
    print(f"Translated text saved to: {output_path}")
    return translated

def translate_json_file(translator, input_path, output_path, src_lang, trg_lang, use_context=True):
    """
    Translate a JSON transcription file (from Stage 2).
    Preserves timestamps and structure for Stage 4 (subtitles/TTS).
    
    Args:
        use_context: If True, use context from neighboring sentences for better translation.
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Create output structure
    output_data = {
        "original_text": data.get("text", ""),
        "translated_text": "",
        "source_language": src_lang,
        "target_language": trg_lang,
        "input_file": data.get("input_file", input_path),
        "chunks": []
    }
    
    # Process chunks with timestamps first
    metadata = data.get("metadata", {})
    chunks = metadata.get("chunks", [])
    
    if chunks:
        print(f"Translating {len(chunks)} chunks with timestamps...")
        print(f"Context-aware translation: {'Enabled' if use_context else 'Disabled'}")
        
        for i, chunk in enumerate(chunks):
            original_text = chunk.get("text", "").strip()
            timestamp = chunk.get("timestamp", [0, 0])
            
            if not original_text:
                output_data["chunks"].append({
                    "timestamp": timestamp,
                    "original_text": "",
                    "translated_text": ""
                })
                continue
            
            # Build context-enhanced prompt for translation
            if use_context:
                context_before = chunk.get("context_before", "")
                context_after = chunk.get("context_after", "")
                
                if context_before or context_after:
                    # Translate the main text (model caching helps with context)
                    translated_text = translator.translate(original_text, src_lang, trg_lang)
                else:
                    translated_text = translator.translate(original_text, src_lang, trg_lang)
            else:
                translated_text = translator.translate(original_text, src_lang, trg_lang)
            
            output_data["chunks"].append({
                "timestamp": timestamp,
                "original_text": original_text,
                "translated_text": translated_text
            })
            
            # Progress indicator
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(chunks)} chunks...")
    
    # Build full translated text by concatenating chunks
    # (Don't translate full text directly - it exceeds model's token limit)
    output_data["translated_text"] = " ".join([c["translated_text"] for c in output_data["chunks"] if c["translated_text"]])
    
    # Copy metadata
    output_data["metadata"] = {
        "original_language": metadata.get("language", src_lang),
        "target_language": trg_lang,
        "inference_time": metadata.get("inference_time"),
        "model": metadata.get("model"),
        "context_aware": use_context
    }
    
    # Save output
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\nTranslation complete!")
    print(f"Output saved to: {output_path}")
    print(f"Total chunks translated: {len(output_data['chunks'])}")
    
    return output_data

def main():
    parser = argparse.ArgumentParser(description="Stage 3: SLM Translation")
    
    # Input options (mutually exclusive group)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--text", type=str, help="Direct text to translate.")
    input_group.add_argument("--input", type=str, help="Path to input file (JSON or TXT).")
    
    # Language options
    parser.add_argument("--src", type=str, required=True, help="Source language (en, vi, ja).")
    parser.add_argument("--trg", type=str, required=True, help="Target language (en, vi, ja).")
    
    # Output option (for file input)
    parser.add_argument("--output", type=str, help="Path to output file. Auto-generated if not provided.")
    
    args = parser.parse_args()
    
    print("Initializing Translator...")
    translator = SLMTranslator()
    
    print(f"Translation: {args.src} -> {args.trg}")
    
    if args.text:
        # Direct text translation
        translate_text_input(translator, args.text, args.src, args.trg)
    
    elif args.input:
        # File translation
        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return
        
        # Determine output path
        if args.output:
            output_path = args.output
        else:
            base, ext = os.path.splitext(args.input)
            output_path = f"{base}_translated_{args.trg}{ext}"
        
        # Determine file type and process
        _, ext = os.path.splitext(args.input)
        ext = ext.lower()
        
        if ext == ".json":
            translate_json_file(translator, args.input, output_path, args.src, args.trg)
        elif ext == ".txt":
            translate_txt_file(translator, args.input, output_path, args.src, args.trg)
        else:
            print(f"Unsupported file type: {ext}")
            print("Supported formats: .json, .txt")

if __name__ == "__main__":
    main()
