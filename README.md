# Intelligent Call Center Analytics Dashboard

An AI-powered Streamlit dashboard for analyzing call center recordings. Upload an audio file (or generate a dummy call), transcribe it using OpenAI's Whisper, analyze sentiment, and flag angry customers automatically.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

- 🎤 **Generate Dummy Calls**: Create test audio files simulating customer complaints
- 🔊 **Speech-to-Text**: Transcribe audio using OpenAI's Whisper model
- 📊 **Sentiment Analysis**: Calculate sentiment scores using VADER (-1.0 to +1.0)
- 🚨 **Angry Customer Detection**: Automatic alerts when sentiment < -0.3
- ✅ **Compliance Checks**: Verify if agents said "Thank you", apologized, etc.

## Prerequisites

### Python Version
- Python 3.9 or higher

### FFmpeg (Required for Whisper)

FFmpeg is **required** for the Whisper speech-to-text model to process audio files.

#### Ubuntu/Debian
```bash
sudo apt update
sudo apt install ffmpeg
```

#### macOS (using Homebrew)
```bash
brew install ffmpeg
```

#### Windows
1. Download FFmpeg from https://ffmpeg.org/download.html
2. Extract the archive
3. Add the `bin` folder to your system PATH

#### Verify Installation
```bash
ffmpeg -version
```

## Installation

1. **Clone the repository**
```bash
git clone https://github.com/yadavanujkumar/Intelligent-Call-Center-Analytics.git
cd Intelligent-Call-Center-Analytics
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

1. **Start the application**
```bash
streamlit run app.py
```

2. **Open your browser** at `http://localhost:8501`

3. **Generate a test call** by clicking "Generate Dummy Call" or upload your own audio file

4. **Click "Analyze Call"** to process the audio and view results

## How It Works

### Workflow

1. **Audio Input**: Generate a dummy call (simulating a billing complaint) or upload your own audio
2. **Transcription**: Whisper model converts speech to text
3. **Sentiment Analysis**: VADER analyzer calculates sentiment score
4. **Alert System**: If sentiment < -0.3, displays "ANGRY CUSTOMER" alert
5. **Compliance Check**: Verifies agent behavior (thanking, apologizing, etc.)

### Whisper Models

Select different Whisper models in the sidebar:
- `tiny`: Fastest, least accurate
- `base`: Good balance (default)
- `small`: More accurate
- `medium`: High accuracy, slower

## Project Structure

```
Intelligent-Call-Center-Analytics/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md          # This file
└── LICENSE            # MIT License
```

## Dependencies

- `streamlit>=1.28.0` - Web UI framework
- `openai-whisper>=20231117` - Speech-to-text transcription
- `gTTS>=2.4.0` - Google Text-to-Speech for dummy calls
- `vaderSentiment>=3.3.2` - Sentiment analysis
- `torch>=2.0.0` - Required for Whisper

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- [VADER Sentiment](https://github.com/cjhutto/vaderSentiment) for sentiment analysis
- [Streamlit](https://streamlit.io/) for the web framework
- [gTTS](https://github.com/pndurette/gTTS) for text-to-speech