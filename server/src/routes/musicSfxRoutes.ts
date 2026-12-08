import express, { Request, Response, Router } from "express";
import { planSongWithOllama } from "../ollamaClient";
import { optimizeChordsWithOllama } from "../ollamaChordClient";
import { AppConfig, proxyWorkerJson } from "../workerProxy";

const VALID_MODES = new Set(["auto", "manual", "hybrid"]);
const VALID_VARIANTS = new Set(["karaoke", "full_song", "instrumental"]);

export function createMusicSfxRouter(config: AppConfig): Router {
  const router = express.Router();
  const fetchImpl = config.fetchImpl || fetch;

  router.get("/api/sfx-list", async (_req: Request, res: Response) => {
    await proxyWorkerJson(config, "GET", "/sfx-list", undefined, 60000, res);
  });

  router.get("/api/sfx/:id", async (req: Request, res: Response) => {
    const sfxId = String(req.params.id ?? "").trim();
    if (!sfxId || !/^[a-zA-Z0-9_-]+$/.test(sfxId)) {
      res.status(400).json({ error: "A valid SFX id is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "GET",
      `/sfx/${encodeURIComponent(sfxId)}`,
      undefined,
      30000,
      res
    );
  });

  router.post("/api/music-plan", async (req: Request, res: Response) => {
    const { prompt, mode = "auto", lyrics, bpm, musicalKey, genre, durationSec } = req.body ?? {};
    if (!prompt || typeof prompt !== "string" || !prompt.trim()) {
      res.status(400).json({ error: "A non-empty prompt string is required." });
      return;
    }
    const rawMode = typeof mode === "string" ? mode.trim().toLowerCase() : "";
    if (!rawMode || !VALID_MODES.has(rawMode)) {
      res.status(400).json({
        error: `Invalid mode '${String(mode)}'. Expected auto, manual, or hybrid.`,
      });
      return;
    }
    const parsedBpm =
      typeof bpm === "number" && Number.isFinite(bpm)
        ? bpm
        : typeof bpm === "string" && bpm.trim() && Number.isFinite(Number(bpm))
          ? Number(bpm)
          : undefined;
    const parsedDur =
      typeof durationSec === "number" && Number.isFinite(durationSec)
        ? durationSec
        : typeof durationSec === "string" && durationSec.trim() && Number.isFinite(Number(durationSec))
          ? Number(durationSec)
          : undefined;

    const result = await planSongWithOllama(
      {
        prompt: prompt.trim(),
        mode: rawMode as "auto" | "manual" | "hybrid",
        lyrics: typeof lyrics === "string" ? lyrics : undefined,
        bpm: parsedBpm,
        musicalKey: typeof musicalKey === "string" ? musicalKey : undefined,
        genre: typeof genre === "string" ? genre : undefined,
        durationSec: parsedDur,
      },
      {
        ollamaUrl: config.ollamaUrl,
        model: config.ollamaModel,
        fetchImpl,
      }
    );
    res.json(result);
  });

  router.post("/api/music-generate", async (req: Request, res: Response) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const rawMode = typeof body.mode === "string" ? body.mode.trim().toLowerCase() : "auto";
    const rawVariant =
      typeof body.variant === "string" ? body.variant.trim().toLowerCase() : "full_song";

    if (!VALID_MODES.has(rawMode)) {
      res.status(400).json({ error: `Invalid mode '${rawMode}'. Expected auto, manual, or hybrid.` });
      return;
    }
    if (!VALID_VARIANTS.has(rawVariant)) {
      res.status(400).json({
        error: `Invalid variant '${rawVariant}'. Expected karaoke, full_song, or instrumental.`,
      });
      return;
    }

    const rawPrompt = typeof body.prompt === "string" ? body.prompt.trim() : "";
    const rawLyrics = typeof body.lyrics === "string" ? body.lyrics.trim() : "";
    const rawGenre = typeof body.genre === "string" ? body.genre.trim() : "";
    const cleanPrompt = rawPrompt || (rawLyrics ? rawGenre || "custom song arrangement" : "");
    if (!cleanPrompt) {
      res.status(400).json({ error: "A non-empty prompt or lyrics string is required." });
      return;
    }

    const payload: Record<string, unknown> = {
      mode: rawMode,
      variant: rawVariant,
      prompt: cleanPrompt,
    };
    if (rawLyrics) payload.lyrics = rawLyrics;

    const bpm = body.bpm;
    if (bpm !== undefined && bpm !== null) {
      if (typeof bpm !== "number" || !Number.isFinite(bpm) || bpm < 40 || bpm > 220) {
        res.status(400).json({ error: "bpm must be a finite number between 40 and 220." });
        return;
      }
      payload.bpm = Math.round(bpm);
    }

    const musicalKey = body.musicalKey ?? body.musical_key;
    if (typeof musicalKey === "string" && musicalKey.trim()) {
      payload.musical_key = musicalKey.trim();
    }

    if (rawGenre) payload.genre = rawGenre;

    const voiceProfileId = body.voiceProfileId ?? body.voice_profile_id;
    if (voiceProfileId !== undefined && voiceProfileId !== null) {
      if (typeof voiceProfileId !== "string") {
        res.status(400).json({ error: "Invalid voiceProfileId format." });
        return;
      }
      const trimmedVoiceId = voiceProfileId.trim();
      if (trimmedVoiceId) {
        if (!/^([a-zA-Z0-9_-]{1,128}|neural:[a-zA-Z0-9_-]+)$/.test(trimmedVoiceId)) {
          res.status(400).json({ error: "Invalid voiceProfileId format." });
          return;
        }
        payload.voice_profile_id = trimmedVoiceId;
      }
    }

    const durationSec = body.durationSec ?? body.duration_sec;
    if (durationSec !== undefined && durationSec !== null) {
      if (
        typeof durationSec !== "number" ||
        !Number.isFinite(durationSec) ||
        durationSec < 2 ||
        durationSec > 30
      ) {
        res.status(400).json({ error: "durationSec must be a finite number between 2 and 30." });
        return;
      }
      payload.duration_sec = durationSec;
    }

    const asyncJob = body.asyncJob ?? body.async_job;
    if (typeof asyncJob === "boolean") {
      payload.async_job = asyncJob;
    }

    await proxyWorkerJson(
      config,
      "POST",
      "/music-generate",
      payload,
      config.aiWorkerTimeoutMs,
      res
    );
  });

  router.get("/api/music-status/:jobId", async (req: Request, res: Response) => {
    const jobId = String(req.params.jobId ?? "").trim();
    if (!jobId) {
      res.status(400).json({ error: "jobId is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "GET",
      `/music-status/${encodeURIComponent(jobId)}`,
      undefined,
      15000,
      res
    );
  });

  // ── ACE-Step 1.5 endpoints ──────────────────────────────────────────────

  /** Pipeline load / dtype / offload status */
  router.get("/api/acestep-status", async (_req: Request, res: Response) => {
    await proxyWorkerJson(config, "GET", "/acestep-status", undefined, 10000, res);
  });

  /**
   * Generate a full song with ACE-Step 1.5 (bfloat16, CPU-offload).
   * Accepts: prompt, lyrics, durationSec (1–unlimited), anchorKey, chordProg[],
   *          songStructure, includeStems, allowRiffs, bpm, variant, quality,
   *          voiceProfileId, seed, asyncJob.
   */
  router.post("/api/generate-song", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const prompt = String(body.prompt ?? "").trim();
    if (!prompt) {
      res.status(400).json({ error: "prompt is required." });
      return;
    }

    // Duration: 1 s to unlimited
    const rawDuration = body.durationSec ?? body.duration_sec ?? 30;
    const durationSec = Math.max(1, Number(rawDuration) || 30);

    const payload: Record<string, unknown> = {
      prompt,
      duration_sec: durationSec,
      variant:     body.variant     ?? "full_song",
      anchor_key:  body.anchorKey   ?? body.anchor_key ?? "C Major",
      allow_riffs: body.allowRiffs  ?? body.allow_riffs ?? true,
      quality:     body.quality     ?? "balanced",
    };

    if (body.lyrics)        payload.lyrics         = String(body.lyrics);
    if (body.chordProg)     payload.chord_prog      = body.chordProg;
    if (body.chord_prog)    payload.chord_prog      = body.chord_prog;
    if (body.songStructure ?? body.song_structure)
      payload.song_structure = String(body.songStructure ?? body.song_structure);
    if (body.riffDirections ?? body.riff_directions)
      payload.riff_directions = String(body.riffDirections ?? body.riff_directions);
    if (body.inferenceSteps != null || body.inference_steps != null)
      payload.inference_steps = Number(body.inferenceSteps ?? body.inference_steps);
    if (body.shift != null)
      payload.shift = Number(body.shift);
    if (body.guidanceScale != null || body.guidance_scale != null)
      payload.guidance_scale = Number(body.guidanceScale ?? body.guidance_scale);
    if (body.includeStems != null || body.include_stems != null)
      payload.include_stems = Boolean(body.includeStems ?? body.include_stems);
    if (body.bpm)           payload.bpm             = Number(body.bpm);
    const songVoiceId = body.voiceProfileId ?? body.voice_profile_id;
    if (songVoiceId !== undefined && songVoiceId !== null) {
      if (typeof songVoiceId !== "string") {
        res.status(400).json({ error: "Invalid voiceProfileId format." });
        return;
      }
      const trimmedSongVoiceId = songVoiceId.trim();
      if (trimmedSongVoiceId) {
        if (!/^([a-zA-Z0-9_-]{1,128}|neural:[a-zA-Z0-9_-]+)$/.test(trimmedSongVoiceId)) {
          res.status(400).json({ error: "Invalid voiceProfileId format." });
          return;
        }
        payload.voice_profile_id = trimmedSongVoiceId;
      }
    }
    if (body.seed != null)  payload.seed            = Number(body.seed);
    if (body.asyncJob != null) payload.async_job    = Boolean(body.asyncJob ?? body.async_job);

    // SFT high-quality songs (plus stems) can exceed default worker timeout on 6 GB VRAM;
    // async jobs return immediately while sync requests get an extended 10-minute ceiling.
    const isAsync = Boolean(body.asyncJob ?? body.async_job) || durationSec > 60;
    if (isAsync) payload.async_job = true;
    const timeoutMs = isAsync ? 30_000 : Math.max(config.aiWorkerTimeoutMs, 600_000);

    await proxyWorkerJson(config, "POST", "/generate-song", payload, timeoutMs, res);
  });

  /** Poll ACE-Step async song job */
  router.get("/api/song-status/:jobId", async (req: Request, res: Response) => {
    const jobId = String(req.params.jobId ?? "").trim();
    if (!jobId) { res.status(400).json({ error: "jobId is required." }); return; }
    await proxyWorkerJson(
      config, "GET", `/song-status/${encodeURIComponent(jobId)}`, undefined, 30000, res
    );
  });

  /**
   * Llama 3.2 chord progression optimizer.
   * Falls back to built-in diatonic suggestion if Ollama is unavailable.
   */
  router.post("/api/optimize-chords", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const anchorKey    = String(body.anchorKey ?? body.anchor_key ?? "A Minor").trim();
    const currentChords: string[] = Array.isArray(body.currentChords ?? body.chord_prog)
      ? (body.currentChords ?? body.chord_prog).map(String)
      : [];
    const mood   = body.mood   ? String(body.mood)   : undefined;
    const genre  = body.genre  ? String(body.genre)  : undefined;
    const songPrompt = body.songPrompt ? String(body.songPrompt) : undefined;
    const songStructure = body.songStructure ? String(body.songStructure) : undefined;
    const allowRiffs = body.allowRiffs !== false;
    const bpm    = typeof body.bpm === "number" ? body.bpm : undefined;
    const durationSec = typeof body.durationSec === "number" ? body.durationSec : undefined;
    const inferenceSteps = typeof body.inferenceSteps === "number" ? body.inferenceSteps : undefined;

    try {
      const result = await optimizeChordsWithOllama({
        anchorKey, currentChords, mood, genre, songPrompt, songStructure, allowRiffs, bpm, durationSec, inferenceSteps,
      });
      res.json(result);
    } catch (err: any) {
      res.status(500).json({ error: err?.message ?? "Chord optimization failed." });
    }
  });

  /** Python diatonic chord suggestion (no Ollama) */
  router.post("/api/suggest-chords", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const payload = {
      anchor_key: body.anchorKey ?? body.anchor_key ?? "C Major",
      num_chords: body.numChords ?? body.num_chords ?? 4,
      mood:       body.mood,
    };
    await proxyWorkerJson(config, "POST", "/suggest-chords", payload, 10000, res);
  });

  return router;
}
