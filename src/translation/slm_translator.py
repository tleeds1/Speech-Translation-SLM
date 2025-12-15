import torch
from transformers import MarianMTModel, MarianTokenizer

class SLMTranslator:
    def __init__(self, device=None):
        """
        Initialize the SLM Translator.
        """
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        print(f"Initializing SLM Translator on {self.device}...")
        
        # Cache loaded models to avoid reloading
        self.models = {}
        self.tokenizers = {}
        
        # Map language pairs to Helsinki-NLP model names
        self.model_map = {
            "en-vi": "Helsinki-NLP/opus-mt-en-vi",
            "vi-en": "Helsinki-NLP/opus-mt-vi-en",
            "en-ja": "Helsinki-NLP/opus-mt-en-jap",
            "ja-en": "Helsinki-NLP/opus-mt-jap-en",
        }

    def _load_model(self, model_name):
        """
        Load model and tokenizer if not already loaded.
        """
        if model_name not in self.models:
            print(f"Loading translation model: {model_name}...")
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name).to(self.device)
            self.models[model_name] = model
            self.tokenizers[model_name] = tokenizer
            
        return self.models[model_name], self.tokenizers[model_name]

    def translate(self, text, src_lang, trg_lang):
        """
        Translate text from src_lang to trg_lang.
        Supports: en, vi, ja.
        """
        if not text or not text.strip():
            return ""
            
        src_lang = src_lang.lower()
        trg_lang = trg_lang.lower()
        
        if src_lang == trg_lang:
            return text

        # Direct translation
        pair = f"{src_lang}-{trg_lang}"
        
        if pair in self.model_map:
            return self._perform_translation(text, self.model_map[pair])
            
        # Pivot translation via English
        # Case 1: VI -> JA (VI -> EN -> JA)
        if src_lang == "vi" and trg_lang == "ja":
            print("Pivoting via English: VI -> EN -> JA")
            text_en = self._perform_translation(text, self.model_map["vi-en"])
            return self._perform_translation(text_en, self.model_map["en-ja"])
            
        # Case 2: JA -> VI (JA -> EN -> VI)
        if src_lang == "ja" and trg_lang == "vi":
            print("Pivoting via English: JA -> EN -> VI")
            text_en = self._perform_translation(text, self.model_map["ja-en"])
            return self._perform_translation(text_en, self.model_map["en-vi"])

        print(f"Warning: No translation path found for {src_lang} -> {trg_lang}")
        return text

    def _perform_translation(self, text, model_name):
        """
        Internal method to run inference.
        """
        model, tokenizer = self._load_model(model_name)
        
        # Tokenize
        encoded = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        
        # Generate
        translated_tokens = model.generate(**encoded)
        
        # Decode
        translated_text = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
        
        return translated_text
