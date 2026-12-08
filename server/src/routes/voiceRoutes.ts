import express, { Request, Response, Router } from "express";
import {
  generatePodcastScriptWithOllama,
  suggestVoiceModulationWithOllama,
} from "../ollamaClient";
import { enhanceVoiceDatasetPromptWithOllama } from "../ollamaVoiceDatasetClient";
import { AppConfig, proxyWorkerJson } from "../workerProxy";

export function createVoiceRouter(config: AppConfig): Router {
  const router = express.Router();
  const fetchImpl = config.fetchImpl || fetch;
  const isUnsafeProfileId = (id: string): boolean =>
    !id || id.includes("..") || id.includes("/") || id.includes("\\");

  router.post("/api/suggest-voice-modulation", async (req: Request, res: Response) => {
    const { description } = req.body ?? {};
    if (!description || typeof description !== "string" || !description.trim()) {
      res.status(400).json({ error: "description is required." });
      return;
    }
    const result = await suggestVoiceModulationWithOllama(description, {
      ollamaUrl: config.ollamaUrl,
      model: config.ollamaModel,
      fetchImpl,
    });
    res.json(result);
  });

  router.get("/api/voice-profiles", async (_req: Request, res: Response) => {
    await proxyWorkerJson(config, "GET", "/voice-profiles", undefined, 10000, res);
  });

  router.post("/api/voice-profiles", async (req: Request, res: Response) => {
    const { name, audioB64, additionalAudioB64List } = req.body ?? {};
    if (!name || !audioB64) {
      res.status(400).json({ error: "name and audioB64 are required." });
      return;
    }
    const payload: Record<string, unknown> = { name, audio_b64: audioB64 };
    // Forward optional additional audio files (any format, any count) to AI worker for concatenation
    if (Array.isArray(additionalAudioB64List) && additionalAudioB64List.length > 0) {
      payload.additional_audio_b64_list = additionalAudioB64List;
    }
    await proxyWorkerJson(
      config,
      "POST",
      "/voice-profiles",
      payload,
      180000, // Allow extra time for multi-file decode + concatenation
      res
    );
  });

  router.put("/api/voice-profiles/:id", async (req: Request, res: Response) => {
    const profileId = String(req.params.id ?? "").trim();
    if (isUnsafeProfileId(profileId)) {
      res.status(400).json({ error: "Invalid profileId." });
      return;
    }
    const { name } = req.body ?? {};
    if (!name || typeof name !== "string" || !name.trim()) {
      res.status(400).json({ error: "name is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "PUT",
      `/voice-profiles/${encodeURIComponent(profileId)}`,
      { name: name.trim() },
      10000,
      res
    );
  });

  router.delete("/api/voice-profiles/:id", async (req: Request, res: Response) => {
    const profileId = String(req.params.id ?? "").trim();
    if (isUnsafeProfileId(profileId)) {
      res.status(400).json({ error: "Invalid profileId." });
      return;
    }
    await proxyWorkerJson(
      config,
      "DELETE",
      `/voice-profiles/${encodeURIComponent(profileId)}`,
      undefined,
      10000,
      res
    );
  });

  router.post("/api/tts-generate", async (req: Request, res: Response) => {
    const {
      text,
      speakerProfileId,
      genericVoice = "female-en-5",
      language = "en",
      speed = 1.0,
      pitchShiftSemitones = 0.0,
      speedFactor = 1.0,
      reverb = 0.0,
    } = req.body ?? {};
    if (!text || typeof text !== "string" || !text.trim()) {
      res.status(400).json({ error: "text is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "POST",
      "/tts-generate",
      {
        text,
        speaker_profile_id: speakerProfileId || undefined,
        generic_voice: genericVoice,
        language,
        speed,
        pitch_shift_semitones: pitchShiftSemitones,
        speed_factor: speedFactor,
        reverb,
      },
      config.aiWorkerTimeoutMs,
      res
    );
  });

  router.post("/api/podcast-script", async (req: Request, res: Response) => {
    const { topic } = req.body ?? {};
    if (!topic || typeof topic !== "string" || !topic.trim()) {
      res.status(400).json({ error: "topic is required." });
      return;
    }
    const result = await generatePodcastScriptWithOllama(topic, {
      ollamaUrl: config.ollamaUrl,
      model: config.ollamaModel,
      fetchImpl,
    });
    res.json(result);
  });

  router.post("/api/podcast-audio", async (req: Request, res: Response) => {
    const { turns, hostAVoice, hostBVoice } = req.body ?? {};
    if (!Array.isArray(turns) || turns.length === 0) {
      res.status(400).json({ error: "turns array is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "POST",
      "/podcast-audio",
      {
        turns,
        host_a_voice: hostAVoice || "en-US-AvaMultilingualNeural",
        host_b_voice: hostBVoice || "en-US-AndrewMultilingualNeural",
      },
      120000,
      res
    );
  });

  // M3: Voice Training, Status, Evaluation & Audio Streaming
  router.post("/api/voice-train", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const rawProfileId = body.profileId ?? body.profile_id;
    if (typeof rawProfileId !== "string" || isUnsafeProfileId(rawProfileId.trim())) {
      res.status(400).json({ error: "Valid profileId is required." });
      return;
    }

    const payload: Record<string, unknown> = {
      profile_id: rawProfileId.trim(),
    };
    const epochs = body.epochs;
    if (epochs !== undefined) payload.epochs = epochs;
    const learningRate = body.learningRate ?? body.learning_rate;
    if (learningRate !== undefined) payload.learning_rate = learningRate;
    const additionalSamplesB64 = body.additionalSamplesB64 ?? body.additional_samples_b64;
    if (additionalSamplesB64 !== undefined) payload.additional_samples_b64 = additionalSamplesB64;
    if (body.sync !== undefined) payload.sync = body.sync;
    // Forward optional Llama-enhanced dataset description to AI worker for logging/reference
    const datasetDescription = body.datasetDescription ?? body.dataset_description;
    if (typeof datasetDescription === "string" && datasetDescription.trim()) {
      payload.dataset_description = datasetDescription.trim();
    }

    await proxyWorkerJson(config, "POST", "/voice-train", payload, config.aiWorkerTimeoutMs, res);
  });

  router.get("/api/voice-train-status/:profileId", async (req: Request, res: Response) => {
    const profileId = String(req.params.profileId ?? "").trim();
    if (isUnsafeProfileId(profileId)) {
      res.status(400).json({ error: "Valid profileId is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "GET",
      `/voice-train-status/${encodeURIComponent(profileId)}`,
      undefined,
      10000,
      res
    );
  });

  router.post("/api/voice-evaluate", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const rawProfileId = body.profileId ?? body.profile_id;
    if (typeof rawProfileId !== "string" || isUnsafeProfileId(rawProfileId.trim())) {
      res.status(400).json({ error: "Valid profileId is required." });
      return;
    }

    const payload: Record<string, unknown> = {
      profile_id: rawProfileId.trim(),
    };
    const testText = body.testText ?? body.test_text;
    if (typeof testText === "string" && testText.trim()) payload.test_text = testText.trim();
    if (body.iteration !== undefined) payload.iteration = body.iteration;

    await proxyWorkerJson(config, "POST", "/voice-evaluate", payload, config.aiWorkerTimeoutMs, res);
  });

  router.get("/api/voice-profiles/:profileId/audio", async (req: Request, res: Response) => {
    const profileId = String(req.params.profileId ?? "").trim();
    if (isUnsafeProfileId(profileId)) {
      res.status(400).json({ error: "Valid profileId is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "GET",
      `/voice-profiles/${encodeURIComponent(profileId)}/audio`,
      undefined,
      15000,
      res
    );
  });

  router.get("/api/voice-profiles/:profileId/quality-guide", async (req: Request, res: Response) => {
    const profileId = String(req.params.profileId ?? "").trim();
    if (isUnsafeProfileId(profileId)) {
      res.status(400).json({ error: "Valid profileId is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "GET",
      `/voice-profiles/${encodeURIComponent(profileId)}/quality-guide`,
      undefined,
      15000,
      res
    );
  });

  router.post("/api/voice-profiles/:profileId/approve", async (req: Request, res: Response) => {
    const profileId = String(req.params.profileId ?? "").trim();
    if (isUnsafeProfileId(profileId)) {
      res.status(400).json({ error: "Valid profileId is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "POST",
      `/voice-profiles/${encodeURIComponent(profileId)}/approve`,
      {},
      15000,
      res
    );
  });

  router.post("/api/voice-profiles/prune", async (req: Request, res: Response) => {
    const { min_similarity, minSimilarity, delete_unapproved, deleteUnapproved } = req.body ?? {};
    const rawMin = min_similarity !== undefined ? min_similarity : minSimilarity;
    let parsedMin = 0.72;
    if (rawMin !== undefined) {
      if (
        typeof rawMin === "boolean" ||
        (typeof rawMin === "string" && rawMin.trim() === "") ||
        Array.isArray(rawMin) ||
        typeof rawMin === "object"
      ) {
        res.status(400).json({ error: "minSimilarity must be a finite number between 0 and 1." });
        return;
      }
      parsedMin = Number(rawMin);
      if (!Number.isFinite(parsedMin) || parsedMin < 0 || parsedMin > 1) {
        res.status(400).json({ error: "minSimilarity must be a finite number between 0 and 1." });
        return;
      }
    }
    await proxyWorkerJson(
      config,
      "POST",
      "/voice-profiles/prune",
      {
        min_similarity: parsedMin,
        delete_unapproved: Boolean(delete_unapproved ?? deleteUnapproved ?? false),
      },
      30000,
      res
    );
  });

  // ── Llama 3.2 Dataset Description Prompt Enhancement ───────────────────────
  router.post("/api/enhance-voice-dataset-prompt", async (req: Request, res: Response) => {
    const { description, filesMeta } = req.body ?? {};
    if (!description || typeof description !== "string" || !description.trim()) {
      res.status(400).json({ error: "description is required." });
      return;
    }
    try {
      const result = await enhanceVoiceDatasetPromptWithOllama(
        description.trim(),
        Array.isArray(filesMeta) ? filesMeta : [],
        {
          ollamaUrl: config.ollamaUrl,
          model: config.ollamaModel,
          fetchImpl,
        }
      );
      res.json(result);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      res.status(500).json({ error: `Dataset prompt enhancement failed: ${msg}` });
    }
  });

  return router;
}
