import express, { Request, Response, Router } from "express";
import {
  enhancePromptWithOllama,
  EnhancedPromptResult,
  generateStampBlendParamsWithOllama,
  PromptEnhanceMode,
} from "../ollamaClient";
import { AppConfig, forwardToWorker, proxyWorkerJson, requestWorkerJson } from "../workerProxy";

export function createBlendRouter(config: AppConfig): Router {
  const router = express.Router();
  const fetchImpl = config.fetchImpl || fetch;

  async function resolvePromptParams(params: {
    prompt: string;
    negativePrompt?: unknown;
    autoEnhance: boolean;
    parameterMode?: "auto" | "manual";
    strength?: unknown;
    guidanceScale?: unknown;
    steps?: unknown;
    featherPx?: unknown;
    colorMatchStrength?: unknown;
    regionCoveragePct?: unknown;
    mode: PromptEnhanceMode;
    sourceDescription?: string;
    defaultStrength: number;
  }) {
    let promptInfo: EnhancedPromptResult | null = null;
    let finalPrompt = params.prompt.trim();
    let finalNegative =
      typeof params.negativePrompt === "string" && params.negativePrompt.trim()
        ? params.negativePrompt.trim()
        : "blurry, low quality, artifacts, deformed, cartoon, seam, mismatched lighting";
    let finalStrength =
      typeof params.strength === "number" ? params.strength : params.defaultStrength;
    let finalGuidance =
      typeof params.guidanceScale === "number" ? params.guidanceScale : 7.5;
    let finalSteps = typeof params.steps === "number" ? params.steps : 28;
    let finalFeatherPx = typeof params.featherPx === "number" ? params.featherPx : 14;
    let finalColorMatch =
      typeof params.colorMatchStrength === "number" ? params.colorMatchStrength : 0.55;

    const useAutoParams = params.parameterMode !== "manual";

    if (params.autoEnhance || useAutoParams) {
      promptInfo = await enhancePromptWithOllama(finalPrompt, {
        ollamaUrl: config.ollamaUrl,
        model: config.ollamaModel,
        regionCoveragePct:
          typeof params.regionCoveragePct === "number" ? params.regionCoveragePct : undefined,
        mode: params.mode,
        sourceDescription: params.sourceDescription,
        fetchImpl,
      });
      if (params.autoEnhance) {
        finalPrompt = promptInfo.positivePrompt;
        if (!params.negativePrompt) {
          finalNegative = promptInfo.negativePrompt;
        }
      }
      if (useAutoParams || typeof params.strength !== "number") {
        finalStrength = promptInfo.recommendedStrength;
      }
      if (useAutoParams || typeof params.guidanceScale !== "number") {
        finalGuidance = promptInfo.recommendedGuidance;
      }
      if (useAutoParams || typeof params.steps !== "number") {
        finalSteps = promptInfo.recommendedSteps;
      }
      if (useAutoParams || typeof params.featherPx !== "number") {
        finalFeatherPx = promptInfo.recommendedFeatherPx;
      }
      if (useAutoParams || typeof params.colorMatchStrength !== "number") {
        finalColorMatch = promptInfo.recommendedColorMatch;
      }
    }

    return {
      promptInfo,
      finalPrompt,
      finalNegative,
      finalStrength,
      finalGuidance,
      finalSteps,
      finalFeatherPx,
      finalColorMatch,
    };
  }

  router.post("/api/enhance-prompt", async (req: Request, res: Response) => {
    const { prompt, regionCoveragePct, mode, sourceDescription } = req.body ?? {};
    if (!prompt || typeof prompt !== "string" || !prompt.trim()) {
      res.status(400).json({ error: "A non-empty prompt string is required." });
      return;
    }

    const result = await enhancePromptWithOllama(prompt, {
      ollamaUrl: config.ollamaUrl,
      model: config.ollamaModel,
      regionCoveragePct:
        typeof regionCoveragePct === "number" ? regionCoveragePct : undefined,
      mode:
        mode === "reference_blend"
          ? "reference_blend"
          : mode === "whole_edit"
            ? "whole_edit"
            : "inpaint",
      sourceDescription: typeof sourceDescription === "string" ? sourceDescription : undefined,
      fetchImpl,
    });

    res.json(result);
  });

  router.post("/api/stamp-blend-assist", async (req: Request, res: Response) => {
    const {
      targetImageB64,
      sourceStampB64,
      prompt,
      regionCoveragePct,
      targetContext,
      stampContext,
    } = req.body ?? {};

    if (!prompt || typeof prompt !== "string" || !prompt.trim()) {
      res.status(400).json({ error: "A non-empty prompt string is required." });
      return;
    }

    const result = await generateStampBlendParamsWithOllama(
      {
        targetImageB64: typeof targetImageB64 === "string" ? targetImageB64 : undefined,
        sourceStampB64: typeof sourceStampB64 === "string" ? sourceStampB64 : undefined,
        prompt: prompt.trim(),
        regionCoveragePct:
          typeof regionCoveragePct === "number" && Number.isFinite(regionCoveragePct)
            ? regionCoveragePct
            : undefined,
        targetContext: typeof targetContext === "string" ? targetContext : undefined,
        stampContext: typeof stampContext === "string" ? stampContext : undefined,
      },
      {
        ollamaUrl: config.ollamaUrl,
        model: config.ollamaModel,
        fetchImpl,
      }
    );

    res.json(result);
  });

  router.post("/api/gan-refine-blend", async (req: Request, res: Response) => {
    const body = req.body ?? {};
    const targetImageB64 = body.targetImageB64 ?? body.target_image_b64;
    const blendedImageB64 = body.blendedImageB64 ?? body.blended_image_b64;
    const maskB64 = body.maskB64 ?? body.mask_b64;
    const featherPx = body.featherPx ?? body.feather_px;
    const runGfpgan = body.runGfpgan ?? body.run_gfpgan;
    const runLamaEdge = body.runLamaEdge ?? body.run_lama_edge;
    const edgeBandPx = body.edgeBandPx ?? body.edge_band_px;
    const colorMatchStrength = body.colorMatchStrength ?? body.color_match_strength;

    if (
      typeof targetImageB64 !== "string" ||
      !targetImageB64.trim() ||
      typeof blendedImageB64 !== "string" ||
      !blendedImageB64.trim() ||
      typeof maskB64 !== "string" ||
      !maskB64.trim()
    ) {
      res.status(400).json({ error: "targetImageB64, blendedImageB64, and maskB64 are required." });
      return;
    }

    try {
      const workerResp = await requestWorkerJson(
        config,
        "POST",
        "/gan-refine-blend",
        {
          target_image_b64: targetImageB64,
          blended_image_b64: blendedImageB64,
          mask_b64: maskB64,
          feather_px: typeof featherPx === "number" && Number.isFinite(featherPx) ? featherPx : 14,
          run_gfpgan: runGfpgan !== undefined ? Boolean(runGfpgan) : true,
          run_lama_edge: runLamaEdge !== undefined ? Boolean(runLamaEdge) : true,
          edge_band_px:
            typeof edgeBandPx === "number" && Number.isFinite(edgeBandPx) ? edgeBandPx : 6,
          color_match_strength:
            typeof colorMatchStrength === "number" && Number.isFinite(colorMatchStrength)
              ? colorMatchStrength
              : 0.6,
        },
        config.aiWorkerTimeoutMs
      );

      if (!workerResp.ok) {
        let parsedError = "";
        if (workerResp.rawText) {
          try {
            const errJson = JSON.parse(workerResp.rawText) as {
              detail?: unknown;
              error?: unknown;
            };
            parsedError = String(errJson.detail || errJson.error || "");
          } catch {
            parsedError = workerResp.rawText;
          }
        }
        res.status(workerResp.status || 502).json({
          error: parsedError || "GAN refine blend failed.",
          detail: workerResp.rawText || undefined,
        });
        return;
      }

      const data = workerResp.data || {};
      const resultB64 = String(data.result_b64 ?? data.resultB64 ?? "");
      if (!resultB64) {
        res.status(502).json({ error: "AI worker returned empty result_b64 for /gan-refine-blend." });
        return;
      }

      res.json({
        resultB64,
        result_b64: resultB64,
        facesDetected: Number(data.faces_detected ?? data.facesDetected ?? 0),
        gfpganApplied: Boolean(data.gfpgan_applied ?? data.gfpganApplied ?? false),
        lamaApplied: Boolean(data.lama_applied ?? data.lamaApplied ?? false),
        elapsedMs: Number(data.elapsed_ms ?? data.elapsedMs ?? 0),
      });
    } catch (err) {
      res.status(502).json({
        error: "Could not reach Python AI worker.",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  router.post("/api/inpaint", async (req: Request, res: Response) => {
    const {
      imageB64,
      maskB64,
      wholeImage = false,
      prompt,
      negativePrompt,
      autoEnhance = true,
      parameterMode = "auto",
      strength,
      guidanceScale,
      steps,
      seed = -1,
      featherPx,
      expandPx = 0,
      paddingRatio = 0.35,
      modelId,
      regionCoveragePct,
      requestId,
    } = req.body ?? {};

    if (!imageB64 || typeof imageB64 !== "string") {
      res.status(400).json({ error: "imageB64 is required." });
      return;
    }
    const isWholeImage = Boolean(wholeImage) || !maskB64 || typeof maskB64 !== "string";
    if (!prompt || typeof prompt !== "string" || !prompt.trim()) {
      res.status(400).json({ error: "prompt is required." });
      return;
    }

    const resolved = await resolvePromptParams({
      prompt,
      negativePrompt,
      autoEnhance,
      parameterMode: parameterMode === "manual" ? "manual" : "auto",
      strength,
      guidanceScale,
      steps,
      featherPx,
      regionCoveragePct,
      mode: isWholeImage ? "whole_edit" : "inpaint",
      defaultStrength: isWholeImage ? 0.55 : 0.88,
    });

    await forwardToWorker(
      config,
      "/inpaint",
      {
        image_b64: imageB64,
        mask_b64: isWholeImage ? undefined : maskB64,
        whole_image: isWholeImage,
        prompt: resolved.finalPrompt,
        negative_prompt: resolved.finalNegative,
        strength: resolved.finalStrength,
        guidance_scale: resolved.finalGuidance,
        steps: resolved.finalSteps,
        seed,
        feather_px: resolved.finalFeatherPx,
        expand_px: expandPx,
        padding_ratio: paddingRatio,
        model_id: modelId || undefined,
        request_id: typeof requestId === "string" ? requestId : undefined,
      },
      resolved,
      res
    );
  });

  router.post("/api/synthesize-blend", async (req: Request, res: Response) => {
    const {
      targetImageB64,
      sourceStampB64,
      targetMaskB64,
      placement,
      prompt,
      negativePrompt,
      autoEnhance = true,
      parameterMode = "auto",
      strength,
      guidanceScale,
      steps,
      seed = -1,
      featherPx,
      paddingRatio = 0.35,
      clipToTargetMask = true,
      colorMatchStrength,
      shadowExpandPx = 6,
      modelId,
      regionCoveragePct,
      sourceDescription,
      requestId,
    } = req.body ?? {};

    if (!targetImageB64 || typeof targetImageB64 !== "string") {
      res.status(400).json({ error: "targetImageB64 is required." });
      return;
    }
    if (!sourceStampB64 || typeof sourceStampB64 !== "string") {
      res.status(400).json({ error: "sourceStampB64 is required." });
      return;
    }
    if (!placement || typeof placement.width !== "number" || typeof placement.height !== "number") {
      res.status(400).json({ error: "Valid placement { x, y, width, height } is required." });
      return;
    }
    if (!prompt || typeof prompt !== "string" || !prompt.trim()) {
      res.status(400).json({ error: "prompt is required." });
      return;
    }

    const resolved = await resolvePromptParams({
      prompt,
      negativePrompt,
      autoEnhance,
      parameterMode: parameterMode === "manual" ? "manual" : "auto",
      strength,
      guidanceScale,
      steps,
      featherPx,
      colorMatchStrength,
      regionCoveragePct,
      mode: "reference_blend",
      sourceDescription: typeof sourceDescription === "string" ? sourceDescription : undefined,
      defaultStrength: 0.0,
    });

    await forwardToWorker(
      config,
      "/synthesize-blend",
      {
        target_image_b64: targetImageB64,
        source_stamp_b64: sourceStampB64,
        target_mask_b64: typeof targetMaskB64 === "string" ? targetMaskB64 : undefined,
        placement: {
          x: Number(placement.x || 0),
          y: Number(placement.y || 0),
          width: Number(placement.width),
          height: Number(placement.height),
          rotation_deg: Number(placement.rotationDeg ?? placement.rotation_deg ?? 0),
        },
        prompt: resolved.finalPrompt,
        negative_prompt: resolved.finalNegative,
        strength: resolved.finalStrength,
        guidance_scale: resolved.finalGuidance,
        steps: resolved.finalSteps,
        seed,
        feather_px: resolved.finalFeatherPx,
        padding_ratio: paddingRatio,
        clip_to_target_mask: Boolean(clipToTargetMask),
        color_match_strength: resolved.finalColorMatch,
        shadow_expand_px: shadowExpandPx,
        model_id: modelId || undefined,
        request_id: typeof requestId === "string" ? requestId : undefined,
      },
      resolved,
      res
    );
  });

  router.post("/api/lama-erase", async (req: Request, res: Response) => {
    const { imageB64, maskB64, expandPx = 4 } = req.body ?? {};
    if (!imageB64 || !maskB64) {
      res.status(400).json({ error: "imageB64 and maskB64 are required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "POST",
      "/lama-erase",
      { image_b64: imageB64, mask_b64: maskB64, expand_px: expandPx },
      config.aiWorkerTimeoutMs,
      res
    );
  });

  router.post("/api/esrgan-upscale", async (req: Request, res: Response) => {
    const { imageB64, outscale = 2.0 } = req.body ?? {};
    if (!imageB64) {
      res.status(400).json({ error: "imageB64 is required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "POST",
      "/esrgan-upscale",
      { image_b64: imageB64, outscale },
      config.aiWorkerTimeoutMs,
      res
    );
  });

  router.post("/api/gfpgan-face", async (req: Request, res: Response) => {
    const { imageB64 } = req.body ?? {};
    if (!imageB64) {
      res.status(400).json({ error: "imageB64 is required." });
      return;
    }
    await proxyWorkerJson(config, "POST", "/gfpgan-face", { image_b64: imageB64 }, config.aiWorkerTimeoutMs, res);
  });

  return router;
}
