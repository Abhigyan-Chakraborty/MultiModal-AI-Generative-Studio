import express, { Request, Response, Router } from "express";
import { planScenesWithOllama, enhanceSceneDialogueWithOllama } from "../ollamaClient";
import { AppConfig, proxyWorkerJson } from "../workerProxy";

type ValidTransition = "cut" | "crossfade" | "fade";

function normalizeTransition(raw: unknown): ValidTransition {
  if (raw === "crossfade" || raw === "fade" || raw === "cut") {
    return raw;
  }
  return "cut";
}

export function createVideoRouter(config: AppConfig): Router {
  const router = express.Router();
  const fetchImpl = config.fetchImpl || fetch;

  router.post("/api/plan-scenes", async (req: Request, res: Response) => {
    const { concept = "", numScenes = 4, mediaContext, fileDirections, preferredStyle } = req.body ?? {};
    if ((!concept || typeof concept !== "string" || !concept.trim()) && !mediaContext) {
      res.status(400).json({ error: "concept or uploaded mediaContext is required." });
      return;
    }
    const result = await planScenesWithOllama(String(concept || ""), Number(numScenes) || 4, {
      ollamaUrl: config.ollamaUrl,
      model: config.ollamaModel,
      fetchImpl,
      mediaContext: typeof mediaContext === "string" ? mediaContext : undefined,
      fileDirections: typeof fileDirections === "string" ? fileDirections : undefined,
      preferredStyle: typeof preferredStyle === "string" ? preferredStyle : undefined,
    });
    res.json(result);
  });

  router.post("/api/generate-video", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const prompt = body.prompt;
    if (!prompt || typeof prompt !== "string" || !prompt.trim()) {
      res.status(400).json({ error: "prompt is required." });
      return;
    }

    const negativePrompt = body.negativePrompt ?? body.negative_prompt;
    const numFrames = body.numFrames ?? body.num_frames ?? 16;
    const durationSec = body.durationSec ?? body.duration_sec ?? 2.0;
    const width = body.width ?? 640;
    const height = body.height ?? 384;
    const steps = body.steps ?? 24;
    const guidanceScale = body.guidanceScale ?? body.guidance_scale ?? 7.5;
    const fps = body.fps ?? 8;
    const seed = body.seed ?? -1;
    const referenceImageB64 = body.referenceImageB64 ?? body.reference_image_b64;
    const requestId = body.requestId ?? body.request_id;
    const fantasize = body.fantasize ?? 0.35;
    const motionIntensity = body.motionIntensity ?? body.motion_intensity ?? 0.6;
    const stylePreset = body.stylePreset ?? body.style_preset ?? "cinematic";

    await proxyWorkerJson(
      config,
      "POST",
      "/generate-video",
      {
        prompt: prompt.trim(),
        negative_prompt: negativePrompt,
        num_frames: numFrames,
        duration_sec: durationSec,
        width,
        height,
        steps,
        guidance_scale: guidanceScale,
        fps,
        seed,
        reference_image_b64: referenceImageB64 || undefined,
        request_id: requestId || undefined,
        fantasize,
        motion_intensity: motionIntensity,
        style_preset: stylePreset,
      },
      config.aiWorkerTimeoutMs,
      res
    );
  });

  router.get("/api/video-preview/:requestId", async (req: Request, res: Response) => {
    const requestId = String(req.params.requestId ?? "").trim();
    if (!requestId) {
      res.status(400).json({ error: "requestId is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "GET",
      `/video-preview/${encodeURIComponent(requestId)}`,
      undefined,
      10000,
      res
    );
  });

  router.post("/api/concatenate-videos", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const rawScenes = Array.isArray(body.scenes) ? body.scenes : null;
    const rawLegacyVideos = Array.isArray(body.sceneVideosB64 ?? body.scene_videos_b64)
      ? (body.sceneVideosB64 ?? body.scene_videos_b64)
      : null;

    const hasScenes = Boolean(rawScenes && rawScenes.length > 0);
    const hasLegacy = Boolean(rawLegacyVideos && rawLegacyVideos.length > 0);

    if (!hasScenes && !hasLegacy) {
      res.status(400).json({ error: "scenes or sceneVideosB64 array is required." });
      return;
    }

    const audioB64 = body.audioB64 ?? body.audio_b64;
    const musicB64 = body.musicB64 ?? body.music_b64;
    const rawMusicVolume = body.musicVolume ?? body.music_volume;
    const parsedMusicVolume =
      rawMusicVolume !== undefined && rawMusicVolume !== null && rawMusicVolume !== ""
        ? Number(rawMusicVolume)
        : undefined;
    const clampedMusicVolume =
      parsedMusicVolume !== undefined && Number.isFinite(parsedMusicVolume)
        ? Math.max(0, Math.min(2, parsedMusicVolume))
        : undefined;

    const rawTransitionSec = body.transitionSec ?? body.transition_sec;
    const parsedTransitionSec =
      rawTransitionSec !== undefined && rawTransitionSec !== null && rawTransitionSec !== ""
        ? Number(rawTransitionSec)
        : undefined;
    const clampedTransitionSec =
      parsedTransitionSec !== undefined && Number.isFinite(parsedTransitionSec)
        ? Math.max(0, Math.min(3, parsedTransitionSec))
        : undefined;

    let normalizedScenes:
      | Array<{
          video_b64: string;
          audio_b64?: string;
          character_lines: Array<{
            character_name: string;
            profile_id: string;
            text: string;
            audio_b64?: string;
          }>;
          sfx_layers: Array<{ sfx_id: string; volume: number }>;
          transition: ValidTransition;
        }>
      | undefined;

    if (hasScenes && rawScenes) {
      normalizedScenes = [];
      for (const item of rawScenes) {
        const videoB64 = item?.video_b64 ?? item?.videoB64;
        if (!videoB64 || typeof videoB64 !== "string") {
          res.status(400).json({ error: "Each scene must include videoB64." });
          return;
        }
        const rawLines = Array.isArray(item?.character_lines ?? item?.characterLines)
          ? (item.character_lines ?? item.characterLines)
          : [];
        const character_lines = rawLines
          .map((line: any) => ({
            character_name: String(line?.character_name ?? line?.characterName ?? "Speaker"),
            profile_id: String(line?.profile_id ?? line?.profileId ?? "en-US-AvaMultilingualNeural"),
            text: String(line?.text ?? ""),
            ...(line?.audio_b64 ?? line?.audioB64
              ? { audio_b64: String(line.audio_b64 ?? line.audioB64) }
              : {}),
          }))
          .filter((l: { text: string; audio_b64?: string }) => Boolean(l.text.trim() || l.audio_b64));

        const rawSfx = Array.isArray(item?.sfx_layers ?? item?.sfxLayers)
          ? (item.sfx_layers ?? item.sfxLayers)
          : [];
        const sfx_layers = rawSfx
          .map((sfx: any) => {
            const trimmedId = String(sfx?.sfx_id ?? sfx?.sfxId ?? "").trim();
            const rawVol = Number(sfx?.volume ?? 0.5);
            const vol = Number.isFinite(rawVol) ? Math.max(0, Math.min(2, rawVol)) : 0.5;
            return {
              sfx_id: trimmedId,
              volume: vol,
            };
          })
          .filter((sfx: { sfx_id: string }) => sfx.sfx_id.length > 0);

        normalizedScenes.push({
          video_b64: videoB64,
          ...(item?.audio_b64 ?? item?.audioB64
            ? { audio_b64: String(item.audio_b64 ?? item.audioB64) }
            : {}),
          character_lines,
          sfx_layers,
          transition: normalizeTransition(item?.transition),
        });
      }
    }

    const workerPayload: Record<string, unknown> = {
      ...(normalizedScenes
        ? {
            scenes: normalizedScenes,
            scene_videos_b64: normalizedScenes.map((s) => s.video_b64),
          }
        : { scene_videos_b64: rawLegacyVideos }),
      audio_b64: audioB64 || undefined,
      music_b64: musicB64 || undefined,
      ...(clampedMusicVolume !== undefined ? { music_volume: clampedMusicVolume } : {}),
      ...(clampedTransitionSec !== undefined ? { transition_sec: clampedTransitionSec } : {}),
    };


    await proxyWorkerJson(
      config,
      "POST",
      "/concatenate-videos",
      workerPayload,
      Math.max(180000, config.aiWorkerTimeoutMs || 0),
      res
    );
  });

  // ── AI SFX Generation from text prompt ─────────────────────────────────────
  // User describes a sound they want (e.g. "heavy rain on a tin roof at night") and
  // we forward it to the AI worker's /generate-sfx endpoint. The worker synthesizes
  // audio using AudioCraft/MusicGen-style models and returns a WAV base64 string.
  router.post("/api/generate-sfx", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const sfxPrompt = body.sfxPrompt ?? body.sfx_prompt;
    if (!sfxPrompt || typeof sfxPrompt !== "string" || !sfxPrompt.trim()) {
      res.status(400).json({ error: "sfxPrompt is required." });
      return;
    }
    const durationSec = typeof body.durationSec === "number" ? body.durationSec : 4;
    const sceneContext = typeof body.sceneContext === "string" ? body.sceneContext.trim() : "";
    await proxyWorkerJson(
      config,
      "POST",
      "/generate-sfx",
      {
        sfx_prompt: sfxPrompt.trim(),
        scene_context: sceneContext || undefined,
        duration_sec: Math.min(30, Math.max(1, durationSec)),
      },
      config.aiWorkerTimeoutMs,
      res
    );
  });

  // ── Llama 3.2 Scene Dialogue / Script Enhancement ──────────────────────────
  // Takes the creator's raw scene script and optionally enhances it with Llama 3.2.
  // The enhanced version adds emotional cues, realistic conversational flow, and
  // inter-character interaction beats — without altering the creator's core intent.
  router.post("/api/enhance-scene-dialogue", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const sceneScript = body.sceneScript ?? body.scene_script;
    if (!sceneScript || typeof sceneScript !== "string" || !sceneScript.trim()) {
      res.status(400).json({ error: "sceneScript is required." });
      return;
    }
    try {
      const result = await enhanceSceneDialogueWithOllama(
        sceneScript.trim(),
        {
          sceneTitle: typeof body.sceneTitle === "string" ? body.sceneTitle : undefined,
          mood: typeof body.mood === "string" ? body.mood : undefined,
          characters: Array.isArray(body.characters) ? body.characters : [],
        },
        {
          ollamaUrl: config.ollamaUrl,
          model: config.ollamaModel,
          fetchImpl,
        }
      );
      res.json(result);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      res.status(500).json({ error: `Scene dialogue enhancement failed: ${msg}` });
    }
  });

  // ── Per-Scene Step-by-Step Dialogue & Composite Audio Synthesis ────────────
  router.post("/api/synthesize-scene-audio", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const rawLines = Array.isArray(body.characterLines ?? body.character_lines)
      ? (body.characterLines ?? body.character_lines)
      : [];
    const character_lines = rawLines.map((line: any) => ({
      character_name: String(line?.character_name ?? line?.characterName ?? "Speaker"),
      profile_id: String(line?.profile_id ?? line?.profileId ?? "en-US-AvaMultilingualNeural"),
      text: String(line?.text ?? ""),
      ...(line?.audio_b64 ?? line?.audioB64
        ? { audio_b64: String(line.audio_b64 ?? line.audioB64) }
        : {}),
      gap_after_sec: Number(line?.gap_after_sec ?? line?.gapAfterSec ?? 0.35),
      volume: Number(line?.volume ?? 1.0),
      include_in_composite: line?.include_in_composite ?? line?.includeInComposite ?? true,
    }));

    const rawSfx = Array.isArray(body.sfxLayers ?? body.sfx_layers)
      ? (body.sfxLayers ?? body.sfx_layers)
      : [];
    const sfx_layers = rawSfx
      .map((sfx: any) => ({
        sfx_id: String(sfx?.sfx_id ?? sfx?.sfxId ?? "").trim(),
        volume: Number(sfx?.volume ?? 0.5),
      }))
      .filter((s: { sfx_id: string }) => s.sfx_id.length > 0);

    await proxyWorkerJson(
      config,
      "POST",
      "/synthesize-scene-audio",
      {
        character_lines,
        sfx_layers,
        generated_sfx_b64: body.generatedSfxB64 ?? body.generated_sfx_b64 ?? undefined,
        sfx_enabled: body.sfxEnabled ?? body.sfx_enabled ?? true,
        target_duration_sec: body.targetDurationSec ?? body.target_duration_sec ?? undefined,
      },
      Math.max(120000, config.aiWorkerTimeoutMs || 0),
      res
    );
  });

  return router;
}
