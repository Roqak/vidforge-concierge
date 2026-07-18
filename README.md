# VidForge Concierge MVP

Topic → Publish-ready faceless YouTube video. No UI, just CLI.

## What It Does

```
Topic → Script (Ollama LLM) → Voiceover (edge-tts) → Stock Footage (Pexels) → Video (FFmpeg/MoviePy) → MP4 Export
```

## Quick Start

```bash
# 1. Clone and setup
cd ~/projects/vidforge-concierge
source .venv/bin/activate

# 2. Start Ollama (in another terminal)
ollama serve

# 3. Generate a video
python src/vidforge.py generate --topic "How to build wealth in your 20s" --duration 180 --output output/my_video.mp4

# 4. Check dependencies
python src/vidforge.py status
```

## Pipeline Steps

| Step | Tool | Input | Output |
|------|------|-------|--------|
| 1. Script | Ollama (phi4-mini) | Topic + target duration | JSON script with hook + scenes |
| 2. Voiceover | edge-tts | Full narration text | MP3 audio file |
| 3. Stock | Pexels API | Scene visual keywords | MP4 clips |
| 4. Assembly | MoviePy + FFmpeg | Audio + clips + script | Final MP4 video |
| 5. Metadata | JSON | All inputs + costs | `output/video.json` |

## Configuration

Copy `.env.example` to `.env` and fill in:

```bash
PEXELS_API_KEY=your_key_here      # Optional — without it, uses colored placeholders
OLLAMA_HOST=http://localhost:11434 # Default Ollama host
OLLAMA_MODEL=phi4-mini             # Any local Ollama model
TTS_VOICE=en-US-AriaNeural         # Edge TTS voice
```

Get a free Pexels API key: https://www.pexels.com/api/

## Cost Model (per video)

| Component | Cost | Notes |
|-----------|------|-------|
| LLM (Ollama) | $0 | Local inference |
| TTS (edge-tts) | $0 | Microsoft's free Edge voices |
| Stock (Pexels) | $0 | Free tier: 200 requests/hour |
| Render (local CPU) | $0.02 | Electricity estimate |
| **Total COGS** | **~$0.02** | vs. $50-150/video for freelancers |

At $29/mo plan (10 videos), margin = **99%**. Real margin with cloud GPU = **65-75%**.

## Validation Phase

This is the **Phase 0 concierge MVP**. Use it to:

1. Generate 20+ videos on real topics
2. Upload them to test YouTube channels
3. Measure: what % get published without manual edits?
4. Track watch time, CTR, and retention
5. Decide: is quality good enough for VidForge V1?

Exit criteria from PRD: ≥60% of videos published without edits.

## Project Structure

```
vidforge-concierge/
├── src/
│   └── vidforge.py          # Main CLI pipeline
├── assets/                   # Fonts, music, overlays (future)
├── data/                     # Script templates, prompts
├── output/                   # Generated videos
├── requirements.txt          # Python deps
├── .env.example              # Config template
└── README.md                 # This file
```

## Next Steps

- [ ] Add Whisper word-level captions
- [ ] Add background music auto-ducking
- [ ] Add thumbnail generation
- [ ] Add YouTube direct upload
- [ ] Replace placeholders with AI-generated b-roll

## License

MIT — Built by KaylonLabs
