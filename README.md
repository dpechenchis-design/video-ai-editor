# Video AI Editor

Automatic video editing tool that removes silences, filler words, and repetitions from your videos. Perfect for creating polished Reels, TikToks, and YouTube Shorts.

## Features

- **Silence removal** — automatically cuts dead air and long pauses
- **Filler word detection** — removes "um", "uh", "like", "basically", etc.
- **AI-powered repeat detection** — uses Claude API to detect and remove false starts and rephrased repetitions
- **Grammar correction** — fixes subtitles grammar using Claude Haiku
- **Auto subtitles** — generates SRT files using Whisper
- **Vertical video output** — optimized for Reels/TikTok/Shorts (9:16)

## Requirements

- Python 3.9+
- FFmpeg
- Whisper (OpenAI)
- Anthropic API key (for AI features)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/video-ai-editor.git
cd video-ai-editor
```

2. Install dependencies:
```bash
pip install openai-whisper anthropic
brew install ffmpeg  # macOS
```

3. Set your Anthropic API key:
```bash
export ANTHROPIC_API_KEY="your-api-key"
```

## Usage

1. Place your video files in the `input/` folder
2. Run the script:
```bash
python edit_video.py
```
3. Find edited videos in the `output/` folder

## Configuration

Edit the config section at the top of `edit_video.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `SILENCE_NOISE_DB` | -30 | Volume threshold for silence detection (dB) |
| `SILENCE_MIN_DURATION` | 0.35 | Minimum silence duration to cut (seconds) |
| `VERTICAL_OUTPUT` | True | Output 9:16 vertical video |
| `USE_GRAMMAR_CORRECTION` | True | Fix subtitle grammar with Claude |
| `USE_LLM_REPEAT_DETECTION` | True | AI-powered repeat/false-start detection |
| `USE_FUZZY_REPEAT_DETECTION` | True | Mechanical fuzzy repeat detection |

## License

MIT
