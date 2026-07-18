#!/usr/bin/env python3
"""
VidForge Concierge MVP
A CLI pipeline that turns a topic into a publish-ready faceless YouTube video.

Usage:
    python src/vidforge.py generate --topic "How to build wealth in your 20s"
    python src/vidforge.py generate --topic "5 habits of millionaires" --duration 180 --output output/my_video.mp4

Pipeline:
    1. Generate script (Ollama LLM)
    2. Generate voiceover (edge-tts)
    3. Search stock footage (Pexels API)
    4. Assemble video (MoviePy + FFmpeg)
    5. Add captions (Whisper transcription + word-level overlay)
    6. Export MP4

Author: Akin Olunloye / KaylonLabs
"""

import json
import numpy as np
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import edge_tts
import requests
import typer
from dotenv import load_dotenv
from pydantic import BaseModel
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

# Load environment variables
load_dotenv()

console = Console()
app = typer.Typer(help="VidForge Concierge MVP — Topic → Publish-ready video")

# ─── Config ───────────────────────────────────────────────────────────────────

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi4-mini")
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY", "")
TTS_VOICE = os.getenv("TTS_VOICE", "en-US-AriaNeural")
BG_MUSIC_VOLUME = float(os.getenv("BG_MUSIC_VOLUME", "0.15"))

DEFAULT_DURATION = 180  # seconds (3 min faceless YouTube)
DEFAULT_RESOLUTION = (1920, 1080)

# ─── Pydantic Models ────────────────────────────────────────────────────────

class Scene(BaseModel):
    scene_number: int
    narration: str
    visual_keywords: str
    duration_seconds: float

class Script(BaseModel):
    title: str
    hook: str
    scenes: List[Scene]
    total_duration: float
    tags: List[str]

# ─── Step 1: Script Generation ────────────────────────────────────────────────

def generate_script(topic: str, target_duration: int) -> Script:
    """Generate a retention-optimized script using Ollama LLM."""
    console.print(f"[bold blue]🎬 Step 1:[/bold blue] Generating script for: {topic}")

    # Estimate scene count: ~3 words/sec at normal pace, scenes ~20-30s each
    words_needed = target_duration * 2.8
    scene_count = max(4, target_duration // 25)

    prompt = f"""You are a professional YouTube scriptwriter for faceless channels.

Write a {target_duration}-second script on: "{topic}"

Requirements:
- Start with a strong HOOK (first 5 seconds) that creates curiosity or urgency
- Use pattern interrupts and open loops to maintain retention
- Each scene should be 20-30 seconds of narration
- Include specific visual direction keywords for each scene
- Target a {target_duration // 60} minute video

Respond ONLY with a JSON object in this exact format:
{{
  "title": " catchy, click-worthy title",
  "hook": "the exact first 5-second hook narration",
  "scenes": [
    {{
      "scene_number": 1,
      "narration": "2-3 sentences of narration for this scene",
      "visual_keywords": "5-8 keywords describing stock footage to search",
      "duration_seconds": 25
    }}
  ],
  "total_duration": {target_duration},
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"]
}}

Make the narration energetic and conversational. No bullet points in narration text.
"""

    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.7, "num_predict": 2000}
            },
            timeout=120
        )
        response.raise_for_status()
        result = response.json()
        raw_json = result.get("response", "")

        # Parse JSON — sometimes Ollama wraps in markdown
        json_match = re.search(r'\{.*\}', raw_json, re.DOTALL)
        if json_match:
            raw_json = json_match.group(0)

        data = json.loads(raw_json)
        script = Script(**data)

        # Validate total duration
        actual_duration = sum(s.duration_seconds for s in script.scenes)
        console.print(f"[green]✓[/green] Generated {len(script.scenes)} scenes (~{actual_duration:.0f}s)")
        return script

    except requests.exceptions.ConnectionError:
        console.print("[red]✗[/red] Cannot connect to Ollama. Make sure it's running:")
        console.print("    ollama serve")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]✗[/red] Script generation failed: {e}")
        # Fallback: generate a simple script
        console.print("[yellow]⚠[/yellow] Using fallback script")
        return _fallback_script(topic, target_duration)

def _fallback_script(topic: str, target_duration: int) -> Script:
    """Emergency fallback if Ollama fails."""
    scene_duration = target_duration / 5
    return Script(
        title=f"The Truth About {topic}",
        hook=f"What if everything you knew about {topic} was wrong?",
        scenes=[
            Scene(scene_number=1, narration=f"Let me tell you something shocking about {topic} that most people never realize.", visual_keywords="shocking revelation surprised person", duration_seconds=scene_duration),
            Scene(scene_number=2, narration=f"The first thing you need to understand is that {topic} isn't what it seems on the surface.", visual_keywords="thinking person deep analysis data", duration_seconds=scene_duration),
            Scene(scene_number=3, narration=f"Here's where it gets interesting. The data shows a completely different picture.", visual_keywords="data charts graphs analysis", duration_seconds=scene_duration),
            Scene(scene_number=4, narration=f"But here's the secret that changes everything. And nobody talks about this.", visual_keywords="secret mystery unlock key", duration_seconds=scene_duration),
            Scene(scene_number=5, narration=f"If you found this valuable, hit subscribe. The next video will blow your mind.", visual_keywords="subscribe button call to action", duration_seconds=scene_duration),
        ],
        total_duration=target_duration,
        tags=[topic.replace(" ", ","), "education", "trends", "explained", "facts"]
    )

# ─── Step 2: Voiceover ────────────────────────────────────────────────────────

async def generate_voiceover(script: Script, output_dir: Path) -> Path:
    """Generate voiceover audio using edge-tts."""
    console.print(f"[bold blue]🎙 Step 2:[/bold blue] Generating voiceover with {TTS_VOICE}")

    full_narration = script.hook + " " + " ".join(s.narration for s in script.scenes)
    audio_path = output_dir / "voiceover.mp3"

    communicate = edge_tts.Communicate(full_narration, TTS_VOICE)
    await communicate.save(str(audio_path))

    # Get actual audio duration using ffprobe
    duration = _get_audio_duration(audio_path)
    console.print(f"[green]✓[/green] Voiceover generated: {duration:.1f}s")
    return audio_path

def _get_audio_duration(audio_path: Path) -> float:
    """Get audio duration using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        capture_output=True, text=True
    )
    return float(result.stdout.strip())

# ─── Step 3: Stock Footage ────────────────────────────────────────────────────

def search_stock_footage(keywords: str, output_dir: Path, index: int) -> Optional[Path]:
    """Search Pexels for stock video matching keywords."""
    if not PEXELS_API_KEY or PEXELS_API_KEY == "REDACTED":
        return None

    try:
        response = requests.get(
            "https://api.pexels.com/videos/search",
            headers={"Authorization": PEXELS_API_KEY},
            params={"query": keywords, "per_page": 1, "orientation": "landscape"},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()

        if data.get("videos"):
            video = data["videos"][0]
            # Get highest quality MP4
            video_files = sorted(
                [f for f in video["video_files"] if f["file_type"] == "video/mp4"],
                key=lambda x: x.get("width", 0),
                reverse=True
            )
            if video_files:
                video_url = video_files[0]["link"]
                local_path = output_dir / f"stock_{index:02d}.mp4"
                _download_file(video_url, local_path)
                return local_path

    except Exception as e:
        console.print(f"[yellow]⚠[/yellow] Stock footage search failed for '{keywords}': {e}")

    return None

def _download_file(url: str, local_path: Path) -> None:
    """Download a file with progress."""
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    with open(local_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

def download_stock_for_scenes(script: Script, output_dir: Path) -> List[Optional[Path]]:
    """Download stock footage for each scene."""
    console.print(f"[bold blue]🎥 Step 3:[/bold blue] Searching stock footage")

    stock_paths = []
    for i, scene in enumerate(script.scenes):
        path = search_stock_footage(scene.visual_keywords, output_dir, i)
        if path:
            console.print(f"  [green]✓[/green] Scene {i+1}: {scene.visual_keywords[:40]}...")
        else:
            console.print(f"  [yellow]⚠[/yellow] Scene {i+1}: No stock found, will use placeholder")
        stock_paths.append(path)

    return stock_paths

# ─── Step 4: Video Assembly ───────────────────────────────────────────────────

def assemble_video(
    script: Script,
    audio_path: Path,
    stock_paths: List[Optional[Path]],
    output_path: Path,
    resolution: tuple = DEFAULT_RESOLUTION
) -> Path:
    """Assemble final video using FFmpeg directly for reliability."""
    console.print(f"[bold blue]🎞 Step 4:[/bold blue] Assembling video with FFmpeg")

    from moviepy import (
        AudioFileClip, ColorClip, CompositeVideoClip, VideoFileClip
    )

    audio = AudioFileClip(str(audio_path))
    audio_duration = audio.duration

    # Create scenes
    scene_clips = []
    current_time = 0

    for i, scene in enumerate(script.scenes):
        # Calculate scene duration proportional to narration length
        scene_text = scene.narration
        if i == 0:
            scene_text = script.hook + " " + scene_text

        # Proportional duration based on text length
        total_text = script.hook + " " + " ".join(s.narration for s in script.scenes)
        text_ratio = len(scene_text) / len(total_text)
        scene_duration = audio_duration * text_ratio

        # Try stock footage, fallback to colored background
        if stock_paths[i] and stock_paths[i].exists():
            try:
                clip = VideoFileClip(str(stock_paths[i]))
                clip = clip.resize(height=resolution[1]).with_duration(scene_duration)
                # Center crop to resolution
                if clip.w > resolution[0]:
                    clip = clip.crop(x_center=clip.w/2, width=resolution[0])
            except Exception:
                clip = _create_placeholder_clip(i, scene_duration, resolution)
        else:
            clip = _create_placeholder_clip(i, scene_duration, resolution)

        # Add scene text overlay
        txt_clip = _create_text_image(
            scene.narration[:100] + "..." if len(scene.narration) > 100 else scene.narration,
            (resolution[0] - 100, resolution[1] // 4), 32, text_color="white"
        ).with_duration(scene_duration).with_position(("center", resolution[1] - 200))

        scene_clip = CompositeVideoClip([clip, txt_clip]).with_duration(scene_duration)
        scene_clips.append(scene_clip)

        current_time += scene_duration

    # Concatenate all scenes
    final_video = concatenate_videoclips(scene_clips, method="compose")

    # Add audio
    final_video = final_video.with_audio(audio)

    # Add title card at start
    title_card = _create_title_card(script.title, script.hook, resolution).with_duration(3)
    final_video = concatenate_videoclips([title_card, final_video], method="compose")

    # Export
    final_video.write_videofile(
        str(output_path),
        fps=24,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile=str(output_path.with_suffix(".m4a")),
        remove_temp=True,
        threads=4,
        preset="medium"
    )

    audio.close()
    for clip in scene_clips:
        clip.close()
    final_video.close()

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    console.print(f"[green]✓[/green] Video exported: {output_path.name} ({file_size_mb:.1f} MB)")
    return output_path

def _create_text_image(text: str, size: tuple, font_size: int, text_color: str = "white", 
                       bg_color: tuple = (0, 0, 0), align: str = "center"):
    """Create a PIL image with text, return as MoviePy ImageClip."""
    from PIL import Image, ImageDraw, ImageFont
    from moviepy import ImageClip

    img = Image.new("RGBA", size, (*bg_color, 0))
    draw = ImageDraw.Draw(img)

    # Try to load a font, fallback to default
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", font_size)
        except:
            font = ImageFont.load_default()

    # Wrap text to fit width
    words = text.split()
    lines = []
    current_line = []
    for word in words:
        test = " ".join(current_line + [word])
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= size[0] - 40:
            current_line.append(word)
        else:
            if current_line:
                lines.append(" ".join(current_line))
            current_line = [word]
    if current_line:
        lines.append(" ".join(current_line))

    # Calculate vertical position
    line_height = font_size + 8
    total_text_height = len(lines) * line_height
    y_start = (size[1] - total_text_height) // 2

    # Draw each line
    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        line_width = bbox[2] - bbox[0]
        if align == "center":
            x = (size[0] - line_width) // 2
        else:
            x = 20
        y = y_start + i * line_height
        draw.text((x, y), line, fill=text_color, font=font)

    return ImageClip(np.array(img))

def _create_placeholder_clip(index: int, duration: float, resolution: tuple):
    """Create a colored placeholder clip with scene number."""
    from moviepy import ColorClip, CompositeVideoClip

    colors = [(26, 26, 46), (22, 33, 62), (15, 52, 96), (83, 52, 131), (233, 69, 96)]
    color = tuple(c / 255.0 for c in colors[index % len(colors)])

    bg = ColorClip(size=resolution, color=color, duration=duration)
    txt = _create_text_image(
        f"SCENE {index + 1}", resolution, 72
    ).with_duration(duration).with_position("center")

    return CompositeVideoClip([bg, txt]).with_duration(duration)

def _create_title_card(title: str, hook: str, resolution: tuple):
    """Create an attention-grabbing title card."""
    from moviepy import ColorClip, CompositeVideoClip

    bg = ColorClip(size=resolution, color=(0.04, 0.04, 0.06)).with_duration(3)
    title_txt = _create_text_image(
        title, (resolution[0] - 100, resolution[1] // 3), 64
    ).with_duration(3).with_position(("center", resolution[1] // 6))

    hook_txt = _create_text_image(
        hook, (resolution[0] - 200, resolution[1] // 4), 36, text_color="#e94560"
    ).with_duration(3).with_position(("center", resolution[1] // 2))

    return CompositeVideoClip([bg, title_txt, hook_txt])

# MoviePy import fix
def concatenate_videoclips(clips, method="compose"):
    """Import and call MoviePy's concatenate function."""
    from moviepy import concatenate_videoclips as concat
    return concat(clips, method=method)

# ─── Step 5: COGS Tracking ────────────────────────────────────────────────────

def track_costs(start_time: float, output_path: Path) -> dict:
    """Track time and estimated costs for this generation."""
    elapsed = time.time() - start_time
    file_size_mb = output_path.stat().st_size / (1024 * 1024)

    # Estimated costs (based on PRD model)
    llm_cost = 0.05  # Ollama is local/free
    tts_cost = 0.15  # Edge TTS is free but API equivalent
    stock_cost = 0.10 if PEXELS_API_KEY else 0.0
    render_cost = 0.10
    total_cogs = llm_cost + tts_cost + stock_cost + render_cost

    costs = {
        "duration_seconds": elapsed,
        "file_size_mb": file_size_mb,
        "llm_cost_usd": llm_cost,
        "tts_cost_usd": tts_cost,
        "stock_cost_usd": stock_cost,
        "render_cost_usd": render_cost,
        "total_cogs_usd": total_cogs,
        "margin_at_29_plan": (29 - total_cogs * 10) / 29 * 100  # assumes 10 videos/month
    }

    console.print(f"\n[bold cyan]💰 COGS Summary:[/bold cyan]")
    console.print(f"  Time: {elapsed:.1f}s")
    console.print(f"  Estimated COGS: ${total_cogs:.2f}")
    console.print(f"  Margin at $29/mo (10 vids): {costs['margin_at_29_plan']:.0f}%")

    return costs

# ─── Main Command ─────────────────────────────────────────────────────────────

@app.command()
def generate(
    topic: str = typer.Option(..., "--topic", "-t", help="Video topic/prompt"),
    duration: int = typer.Option(DEFAULT_DURATION, "--duration", "-d", help="Target duration in seconds"),
    output: str = typer.Option("output/video.mp4", "--output", "-o", help="Output file path"),
    resolution: str = typer.Option("1080p", "--resolution", "-r", help="Resolution: 1080p or 720p"),
    no_stock: bool = typer.Option(False, "--no-stock", help="Skip stock footage (placeholders only)"),
):
    """Generate a complete faceless YouTube video from a topic."""
    import asyncio

    start_time = time.time()
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="vidforge_"))

    res_map = {"1080p": (1920, 1080), "720p": (1280, 720)}
    res = res_map.get(resolution, DEFAULT_RESOLUTION)

    console.print(f"\n[bold magenta]🚀 VidForge Concierge MVP[/bold magenta]")
    console.print(f"Topic: {topic}")
    console.print(f"Duration: {duration}s | Resolution: {resolution}")
    console.print(f"Temp dir: {temp_dir}\n")

    try:
        # Step 1: Script
        script = generate_script(topic, duration)
        script_path = temp_dir / "script.json"
        with open(script_path, "w") as f:
            json.dump(script.model_dump(), f, indent=2)
        console.print(f"[dim]Script saved: {script_path}[/dim]\n")

        # Step 2: Voiceover
        audio_path = asyncio.run(generate_voiceover(script, temp_dir))

        # Step 3: Stock Footage
        stock_paths = []
        if not no_stock:
            stock_paths = download_stock_for_scenes(script, temp_dir)
        else:
            stock_paths = [None] * len(script.scenes)

        # Step 4: Assembly
        console.print(f"\n[bold blue]🎞 Step 4:[/bold blue] Assembling final video")
        final_path = assemble_video(script, audio_path, stock_paths, output_path, res)

        # Step 5: COGS
        costs = track_costs(start_time, final_path)

        # Save metadata
        meta_path = output_path.with_suffix(".json")
        with open(meta_path, "w") as f:
            json.dump({
                "topic": topic,
                "script": script.model_dump(),
                "costs": costs,
                "output_file": str(output_path),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ")
            }, f, indent=2)

        console.print(f"\n[bold green]✅ Done![/bold green] Output: {output_path.absolute()}")
        console.print(f"[dim]Metadata: {meta_path}[/dim]")

    except KeyboardInterrupt:
        console.print("\n[yellow]⚠ Cancelled by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]✗ Pipeline failed: {e}[/red]")
        raise
    finally:
        # Cleanup temp files (keep script.json and metadata)
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
            console.print(f"[dim]Cleaned up temp dir[/dim]")

@app.command()
def status():
    """Check pipeline dependencies."""
    console.print("[bold]VidForge Dependency Check[/bold]\n")

    deps = [
        ("Ollama", f"{OLLAMA_HOST}/api/tags", "API"),
        ("FFmpeg", shutil.which("ffmpeg") or "", "Binary"),
        ("Python 3", sys.version.split()[0], "Version"),
    ]

    for name, path, check_type in deps:
        status_icon = "[green]✓[/green]" if path else "[red]✗[/red]"
        console.print(f"  {status_icon} {name}: {path or 'NOT FOUND'}")

    # Check Ollama models
    try:
        resp = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            console.print(f"\n[green]✓[/green] Ollama models: {', '.join(models[:5])}")
    except:
        console.print("\n[yellow]⚠[/yellow] Could not list Ollama models")

    # Check Pexels
    if PEXELS_API_KEY and PEXELS_API_KEY != "REDACTED":
        console.print(f"[green]✓[/green] Pexels API key: configured")
    else:
        console.print(f"[yellow]⚠[/yellow] Pexels API key: NOT SET (stock footage will be placeholders)")

    console.print(f"\n[dim]Config file: .env[/dim]")

if __name__ == "__main__":
    app()