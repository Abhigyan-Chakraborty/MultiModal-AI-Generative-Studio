"""FastAPI router for procedural SFX library, AI music generation, and ACE-Step 1.5 song generation."""

from __future__ import annotations

import uuid
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from music_pipeline import music_pipeline, plan_song
from sfx_generator import get_sfx_b64, list_sfx
from acestep_pipeline import acestep_pipeline, suggest_chords_from_key

router = APIRouter(tags=["music-sfx"])

# ---------------------------------------------------------------------------
# Existing models (unchanged)
# ---------------------------------------------------------------------------

class MusicPlanRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    prompt: str = Field(..., min_length=1)
    mode: Literal["auto", "manual", "hybrid"] = "auto"
    lyrics: Optional[str] = None
    bpm: Optional[int] = Field(default=None, ge=40, le=220)
    musical_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("musical_key", "musicalKey"),
    )
    genre: Optional[str] = None
    duration_sec: Optional[float] = Field(
        default=None,
        ge=2.0,
        le=60.0,
        validation_alias=AliasChoices("duration_sec", "durationSec"),
    )


class MusicGenerateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    mode: Literal["auto", "manual", "hybrid"] = "auto"
    variant: Literal["karaoke", "full_song", "instrumental"] = "instrumental"
    prompt: str = Field(..., min_length=1)
    lyrics: Optional[str] = None
    bpm: Optional[int] = Field(default=None, ge=40, le=220)
    musical_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("musical_key", "musicalKey"),
    )
    genre: Optional[str] = None
    voice_profile_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("voice_profile_id", "voiceProfileId"),
    )
    duration_sec: float = Field(
        default=12.0,
        ge=2.0,
        le=30.0,
        validation_alias=AliasChoices("duration_sec", "durationSec"),
    )
    async_job: bool = Field(
        default=False,
        validation_alias=AliasChoices("async_job", "asyncJob"),
    )


# ---------------------------------------------------------------------------
# ACE-Step 1.5 song generation models
# ---------------------------------------------------------------------------

class AceStepGenerateRequest(BaseModel):
    """Full song generation via ACE-Step 1.5 (bfloat16, CPU-offload, 1 s – unlimited)."""
    model_config = ConfigDict(populate_by_name=True)

    # Core
    prompt: str = Field(..., min_length=1, description="Style / mood / genre description")
    lyrics: Optional[str] = Field(
        default=None,
        description="Full lyrics. Use [Verse], [Chorus], [Bridge] tags to mark sections."
    )
    variant: Literal["full_song", "instrumental", "karaoke"] = Field(
        default="full_song",
        description="full_song = vocals+instruments; instrumental = no vocals; karaoke = backing only"
    )

    # Duration — 1 s to unlimited (chunked >600 s), user's choice
    duration_sec: float = Field(
        default=30.0,
        ge=1.0,
        description="Song duration in seconds (1s to unlimited). Fill with lyrics if present.",
        validation_alias=AliasChoices("duration_sec", "durationSec"),
    )

    # Chord & key settings
    anchor_key: str = Field(
        default="C Major",
        description="Main scale / key anchor for the whole song (e.g. 'A Minor', 'F# Dorian').",
        validation_alias=AliasChoices("anchor_key", "anchorKey"),
    )
    chord_prog: Optional[list[str]] = Field(
        default=None,
        description="Chord progression to cycle (e.g. ['Am','F','C','G']). Leave null to auto-generate.",
        validation_alias=AliasChoices("chord_prog", "chordProg"),
    )
    allow_riffs: bool = Field(
        default=True,
        description="Allow the model to add passing chords, riffs, ornaments around the progression.",
        validation_alias=AliasChoices("allow_riffs", "allowRiffs"),
    )
    bpm: Optional[int] = Field(default=None, ge=40, le=300, description="Beats per minute")

    # Quality
    quality: Literal["draft", "balanced", "high", "ultra"] = Field(
        default="balanced",
        description="draft=8 steps (fastest), balanced=8 (turbo), high=12, ultra=16 inference steps"
    )

    # Voice cloning via existing voice profile
    voice_profile_id: Optional[str] = Field(
        default=None,
        description="Voice profile ID to use as reference timbre for vocal generation.",
        validation_alias=AliasChoices("voice_profile_id", "voiceProfileId"),
    )

    # Seed for reproducibility
    seed: Optional[int] = Field(default=None, description="RNG seed for reproducible results")

    song_structure: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("song_structure", "songStructure"),
    )
    riff_directions: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("riff_directions", "riffDirections"),
    )
    inference_steps: Optional[int] = Field(
        default=None,
        ge=4,
        le=60,
        validation_alias=AliasChoices("inference_steps", "inferenceSteps"),
    )
    shift: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    guidance_scale: Optional[float] = Field(
        default=None,
        ge=1.0,
        le=15.0,
        validation_alias=AliasChoices("guidance_scale", "guidanceScale"),
    )
    include_stems: bool = Field(
        default=True,
        validation_alias=AliasChoices("include_stems", "includeStems"),
    )

    # Async mode for long songs
    async_job: bool = Field(
        default=False,
        description="Run as background job (recommended for >60 s). Poll /song-status/{job_id}.",
        validation_alias=AliasChoices("async_job", "asyncJob"),
    )


class ChordSuggestRequest(BaseModel):
    """Request chord suggestions (pure-Python fallback, optionally Llama-enhanced server-side)."""
    model_config = ConfigDict(populate_by_name=True)

    anchor_key: str = Field(
        default="A Minor",
        description="Root key / mode anchor (e.g. 'D Dorian', 'G Major', 'E Blues')",
        validation_alias=AliasChoices("anchor_key", "anchorKey"),
    )
    num_chords: int = Field(
        default=4,
        ge=2,
        le=12,
        description="How many chord slots to suggest",
        validation_alias=AliasChoices("num_chords", "numChords"),
    )
    mood: Optional[str] = Field(
        default=None,
        description="Optional mood/style hint (e.g. 'melancholic', 'uplifting', 'tense')"
    )


# ---------------------------------------------------------------------------
# Async song job store (in-process, ephemeral)
# ---------------------------------------------------------------------------
_song_jobs: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Existing endpoints (unchanged)
# ---------------------------------------------------------------------------

@router.get("/sfx-list")
def sfx_list_endpoint() -> dict:
    """List all 10 procedural ambient SFX WAV files (auto-generating cache if missing)."""
    return {"items": list_sfx()}


@router.get("/sfx/{sfx_id}")
def sfx_audio_endpoint(sfx_id: str) -> dict:
    """Retrieve a cached procedural SFX WAV encoded as base64 data URL."""
    try:
        return get_sfx_b64(sfx_id.strip())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown SFX id '{sfx_id}'") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load SFX '{sfx_id}': {exc}") from exc


@router.post("/music-plan")
def music_plan_endpoint(req: MusicPlanRequest) -> dict:
    """Plan song metadata (title, lyrics, BPM, key, genre, instrument prompt) locally."""
    clean_prompt = req.prompt.strip()
    if not clean_prompt:
        raise HTTPException(status_code=400, detail="prompt must be a non-empty string")
    return plan_song(
        prompt=clean_prompt,
        mode=req.mode,
        lyrics=req.lyrics,
        bpm=req.bpm,
        musical_key=req.musical_key,
        genre=req.genre,
        duration_sec=req.duration_sec,
    )


@router.post("/music-generate")
def music_generate_endpoint(req: MusicGenerateRequest) -> dict:
    """Generate Karaoke, Full Song, or Pure Instrumental music (legacy MusicGen pipeline)."""
    clean_prompt = req.prompt.strip()
    if not clean_prompt:
        raise HTTPException(status_code=400, detail="prompt must be a non-empty string")

    kwargs = {
        "mode": req.mode,
        "variant": req.variant,
        "prompt": clean_prompt,
        "lyrics": req.lyrics,
        "bpm": req.bpm,
        "musical_key": req.musical_key,
        "genre": req.genre,
        "voice_profile_id": req.voice_profile_id,
        "duration_sec": req.duration_sec,
    }
    try:
        if req.async_job:
            return music_pipeline.start_music_job(**kwargs)
        return music_pipeline.generate_music(**kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        if "aborted" in str(exc).lower():
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        raise HTTPException(status_code=500, detail=f"Music generation failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Music generation failed: {exc}") from exc


@router.get("/music-status/{job_id}")
def music_status_endpoint(job_id: str) -> dict:
    """Poll progress and result audio for a (legacy) music generation job."""
    status = music_pipeline.get_job_status(job_id.strip())
    if status is None:
        raise HTTPException(status_code=404, detail=f"Music job '{job_id}' not found")
    return status


# ── AI-Generated SFX from text prompt ────────────────────────────────────────

class GenerateSfxRequest(BaseModel):
    """Request to synthesize a realistic SFX audio clip from a text prompt."""
    sfx_prompt: str = Field(..., min_length=1, description="Text description of the sound (e.g. 'heavy rain on tin roof at night')")
    scene_context: Optional[str] = Field(default=None, description="Optional scene description to guide sound design")
    duration_sec: float = Field(default=4.0, ge=1.0, le=30.0, description="Desired audio duration in seconds")


@router.post("/generate-sfx")
def generate_sfx_from_prompt(req: GenerateSfxRequest) -> dict:
    """Synthesize a realistic ambient SFX clip from a text prompt using the music pipeline.

    Falls back to the closest matching procedural SFX from the library if the AI model
    cannot generate audio (mock mode or model not loaded).

    Returns a WAV audio base64 data URL.
    """
    prompt = req.sfx_prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="sfx_prompt must be non-empty")

    try:
        full_prompt = prompt
        if req.scene_context:
            full_prompt = f"{prompt}. Scene context: {req.scene_context.strip()}"

        result = music_pipeline.generate_music(
            mode="auto",
            variant="instrumental",
            prompt=full_prompt,
            duration_sec=float(req.duration_sec),
        )

        if result.get("audio_b64"):
            return {
                "audio_b64": result["audio_b64"],
                "duration_sec": req.duration_sec,
                "sfx_prompt": prompt,
                "generated_by": "ai",
                "model": result.get("model_id", "music-gen"),
                "elapsed_ms": result.get("elapsed_ms", 0),
            }
    except Exception:
        pass

    all_sfx = list_sfx()
    prompt_lower = prompt.lower()
    fallback_id: str = all_sfx[0]["id"] if all_sfx else "rain"

    keyword_map = {
        "rain": ["rain", "drizzle", "shower", "downpour", "storm", "wet"],
        "birds": ["bird", "chirp", "tweet", "morning", "forest", "jungle", "dawn"],
        "ocean_waves": ["ocean", "wave", "sea", "beach", "water", "tide"],
        "thunder": ["thunder", "lightning", "storm", "electrical", "boom"],
        "wind": ["wind", "breeze", "gust", "air", "howl"],
        "city_traffic": ["city", "traffic", "urban", "car", "street", "horn", "busy"],
        "forest_ambience": ["forest", "nature", "trees", "woodland", "outdoor"],
        "campfire_crackling": ["fire", "campfire", "crackle", "hearth", "flame", "warm"],
        "dog_barking": ["dog", "bark", "animal", "pet"],
        "cat_meowing": ["cat", "meow", "purr", "kitten"],
    }
    best_score = -1
    for sfx_id, keywords in keyword_map.items():
        score = sum(1 for kw in keywords if kw in prompt_lower)
        if score > best_score:
            best_score = score
            fallback_id = sfx_id

    try:
        sfx_data = get_sfx_b64(fallback_id)
        return {
            "audio_b64": sfx_data["audio_b64"],
            "duration_sec": sfx_data.get("duration_sec", req.duration_sec),
            "sfx_prompt": prompt,
            "generated_by": "procedural_fallback",
            "matched_sfx_id": fallback_id,
            "elapsed_ms": 0,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SFX generation failed: {exc}") from exc


# ---------------------------------------------------------------------------
# ACE-Step 1.5 endpoints
# ---------------------------------------------------------------------------

@router.get("/acestep-status")
def acestep_status_endpoint() -> dict:
    """Return ACE-Step pipeline load status and bfloat16/offload configuration."""
    return acestep_pipeline.status


@router.post("/generate-song")
def generate_song_endpoint(req: AceStepGenerateRequest) -> dict:
    """Generate a full song with ACE-Step 1.5 (bfloat16, CPU-offload).

    Supports 1 s – 600 s duration, full lyrics with section tags,
    chord progression anchored to a main scale, and voice cloning
    via an existing voice profile as reference audio.

    Use async_job=true for songs longer than ~60 s and poll /song-status/{job_id}.
    """
    from pathlib import Path
    import base64

    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt must be non-empty")

    # Load reference audio from voice profile if requested
    ref_audio_b64: Optional[str] = None
    if req.voice_profile_id and req.voice_profile_id.strip():
        from voice_pipeline import VOICE_PROFILES_DIR, voice_pipeline
        try:
            safe_pid = voice_pipeline._validate_profile_id(req.voice_profile_id.strip())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        profile_path = Path(VOICE_PROFILES_DIR) / f"{safe_pid}.wav"
        if not profile_path.resolve().is_relative_to(Path(VOICE_PROFILES_DIR).resolve()):
            raise HTTPException(status_code=400, detail=f"Invalid voice profile ID: {safe_pid!r}")
        if profile_path.exists():
            with open(profile_path, "rb") as f:
                ref_audio_b64 = "data:audio/wav;base64," + base64.b64encode(f.read()).decode()
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Voice profile '{safe_pid}' not found"
            )

    gen_kwargs = dict(
        prompt=prompt,
        lyrics=req.lyrics,
        duration_sec=req.duration_sec,
        anchor_key=req.anchor_key,
        chord_prog=req.chord_prog,
        allow_riffs=req.allow_riffs,
        bpm=req.bpm,
        variant=req.variant,
        quality=req.quality,
        reference_audio_b64=ref_audio_b64,
        seed=req.seed,
        song_structure=req.song_structure,
        riff_directions=req.riff_directions,
        inference_steps=req.inference_steps,
        shift=req.shift,
        guidance_scale=req.guidance_scale,
        include_stems=req.include_stems,
    )

    if req.async_job:
        job_id = str(uuid.uuid4())
        acestep_pipeline.generate_async(job_id, gen_kwargs, _song_jobs)
        return {"job_id": job_id, "status": "pending"}

    try:
        return acestep_pipeline.generate(**gen_kwargs)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Song generation failed: {exc}") from exc


@router.get("/song-status/{job_id}")
def song_status_endpoint(job_id: str) -> dict:
    """Poll ACE-Step async song generation job status.

    Returns status='pending'|'running'|'done'|'error'.
    When done, 'result' contains the full generation response.
    """
    job = _song_jobs.get(job_id.strip())
    if job is None:
        raise HTTPException(status_code=404, detail=f"Song job '{job_id}' not found")
    return job


@router.post("/suggest-chords")
def suggest_chords_endpoint(req: ChordSuggestRequest) -> dict:
    """Suggest a diatonic chord progression for a given key/mode.

    Pure-Python fallback always works; Llama 3.2 enhancement is handled
    server-side via /api/optimize-chords (Express → Ollama).
    """
    try:
        chords = suggest_chords_from_key(req.anchor_key, length=req.num_chords)
        return {
            "anchor_key": req.anchor_key,
            "suggested_chords": chords,
            "mood_hint": req.mood,
            "source": "diatonic_python_fallback",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chord suggestion failed: {exc}") from exc
