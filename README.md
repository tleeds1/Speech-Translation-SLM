# Speech Translation SLM

> **Real-time Speech Translation using Small Language Models**

A lightweight, end-to-end speech translation pipeline that converts spoken audio into translated text and speech. Built with efficiency in mind using small but powerful language models.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![Whisper](https://img.shields.io/badge/ASR-Whisper--base-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Features

- **Real-time Speech Recording** - Record from microphone and get instant translation
- **Audio File Translation** - Upload MP3, WAV, M4A, FLAC files for batch processing
- **SRT Subtitle Translation** - Translate subtitle files while preserving timestamps
- **Text-to-Speech** - Listen to translated text using natural-sounding voices
- **Multi-language Support** - English ↔ Vietnamese ↔ Japanese

## Screenshots

### Real-time Speech Translation
Record from microphone, transcribe with ASR, translate, and edit results with post-editing support.

![Real-time Translation](imgs/option1.png)

### Audio File Translation
Upload audio files (MP3, WAV, M4A, FLAC) for batch processing with SRT subtitle generation.

![File Translation](imgs/option2.png)

### SRT Subtitle Translation
Translate existing SRT subtitle files while preserving timestamps.

![SRT Translation](imgs/option3.png)

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Stage 1   │ --> │   Stage 2   │ --> │   Stage 3   │ --> │   Stage 4   │
│ Preprocess  │     │     ASR     │     │ Translation │     │   Output    │
│  (Audio)    │     │  (Whisper)  │     │ (Helsinki)  │     │  (Web UI)   │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
```

| Stage | Component | Model/Tech |
|-------|-----------|------------|
| 1 | Audio Preprocessing | librosa, noisereduce |
| 2 | Speech Recognition | openai/whisper-base |
| 3 | Translation | Helsinki-NLP/opus-mt-* |
| 4 | Web Interface | FastAPI + HTML/JS |

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Speech_translation_SLM.git
cd Speech_translation_SLM

# Install dependencies
pip install -r requirements.txt
```

### Run the Web Application

```bash
cd src
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 in your browser.

### CLI Usage

```bash
# Stage 1: Audio Preprocessing
python src/main_stage1.py --input audio.mp3 --output output/processed.wav

# Stage 2: Speech Recognition
python src/main_stage2.py --input audio.mp3 --lang en

# Stage 3: Translation
python src/main_stage3.py --input output/transcription_result.json --src en --trg vi
```

## Project Structure

```
Speech_translation_SLM/
├── src/
│   ├── preprocessing/     # Audio preprocessing (Stage 1)
│   ├── asr/              # Speech recognition (Stage 2)
│   ├── translation/      # Text translation (Stage 3)
│   └── api/              # FastAPI web server (Stage 4)
├── frontend/             # Web UI (HTML/CSS/JS)
├── test/                 # Test audio files
├── output/               # Generated outputs
└── requirements.txt
```

## Configuration

### Supported Languages

| Code | Language |
|------|----------|
| `en` | English |
| `vi` | Vietnamese |
| `ja` | Japanese |

### Model Options

- **ASR**: `whisper-tiny`, `whisper-base` (default), `whisper-small`
- **Translation**: Helsinki-NLP models with pivot translation for unsupported pairs

## Requirements

- Python 3.10+
- CUDA-compatible GPU (recommended)
- FFmpeg (for audio processing)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License.

---