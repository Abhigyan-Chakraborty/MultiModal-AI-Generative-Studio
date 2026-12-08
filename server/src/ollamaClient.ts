export type AutoPresetId =
  | "exact_blend"
  | "natural_harmonize"
  | "creative_adapt"
  | "subtle_retouch"
  | "realistic_replace"
  | "creative_transform";

export interface EnhancedPromptResult {
  positivePrompt: string;
  negativePrompt: string;
  presetId: AutoPresetId;
  presetLabel: string;
  recommendedStrength: number;
  recommendedGuidance: number;
  recommendedSteps: number;
  recommendedFeatherPx: number;
  recommendedColorMatch: number;
  reasoning: string;
  enhancedBy: "ollama" | "fallback";
  model: string;
  warning?: string;
}

export interface OllamaHealth {
  reachable: boolean;
  model: string;
  modelAvailable: boolean;
  availableModels: string[];
  error?: string;
}

export type PromptEnhanceMode = "inpaint" | "reference_blend" | "whole_edit";

export interface EnhancePromptOptions {
  ollamaUrl?: string;
  model?: string;
  timeoutMs?: number;
  regionCoveragePct?: number;
  mode?: PromptEnhanceMode;
  sourceDescription?: string;
  fetchImpl?: typeof fetch;
}

const DEFAULT_NEGATIVE =
  "blurry, distorted, low resolution, plastic texture, cartoon, anime, painting, harsh seam, mismatched lighting, color bleeding, artifacts, watermark";

const BLEND_NEGATIVE =
  "cutout sticker, hard outline, floating object, mismatched color temperature, double shadow, harsh seam, plastic look, blurry, artifacts";

const SYSTEM_PROMPT = `You are an expert photorealistic Photoshop retoucher and Stable Diffusion inpainting prompt engineer.
The user selected a specific masked region of an image and wrote an edit instruction.
Transform their request into a concise, subject-first image-inpainting prompt describing the NEW or EDITED content clearly inside the mask so it integrates naturally with surrounding lighting, shadows, perspective, and film grain.

IMPORTANT RULES:
- Put the main requested subject FIRST (e.g., "bright glowing full moon with detailed lunar craters in twilight sky..." or "realistic man standing on cobblestone path, natural sunlight...").
- NEVER mention canvas percentages like "5% of the canvas", "existing scene", or meta-words like "mask", "inpaint", or "add here".
- In negativePrompt, list ONLY bad quality nouns/adjectives (NEVER write the word "no" like "no stars" — write "blurry, faint, washed out, missing subject, deformed, cartoon, watermark, artifacts").
- When the user asks to CREATE, ADD, INSERT, or REPLACE an object/person/moon, set recommendedStrength between 0.90 and 0.98 so the object generates crisply instead of fading into the background! Use 0.55-0.75 only for subtle lighting/color retouching.

Return ONLY valid JSON with these exact keys:
{
  "positivePrompt": "string (15-40 words, subject-first concrete visual descriptors + matching lighting)",
  "negativePrompt": "string (comma-separated artifacts to avoid, NO 'no ' prefixes)",
  "recommendedStrength": number (0.90-0.98 for adding/creating/replacing objects, 0.55-0.75 for subtle retouch),
  "recommendedGuidance": number (between 7.0 and 9.0),
  "reasoning": "string (1 short sentence explaining the photographic choices)"
}`;

const WHOLE_EDIT_SYSTEM_PROMPT = `You are an expert photorealistic Photoshop retoucher and Stable Diffusion Img2Img prompt engineer.
The user wants to edit or transform the ENTIRE image directly from their prompt without a mask.
Transform their request into a vivid, subject-first, photorealistic visual prompt describing the exact requested subject or transformation clearly integrated into the scene.

IMPORTANT STRENGTH GUIDE:
- If the user asks to CREATE, ADD, INSERT, GENERATE, or PLACE a new object, person, statue, vehicle, moon, or focal subject with no mask: put the requested subject FIRST in concrete detail, and set recommendedStrength between 0.84 and 0.90 (low strength like 0.45 keeps the empty background unchanged and prevents the subject from appearing!).
- For major scene/weather/style changes: set recommendedStrength between 0.65 and 0.78.
- For lighting, color temperature, golden hour, or mood retouching only: set recommendedStrength between 0.38 and 0.55.

Return ONLY valid JSON with these exact keys:
{
  "positivePrompt": "string (15-40 words, subject-first photorealistic descriptors, zero meta-words like 'edit image' or 'mask')",
  "negativePrompt": "string (comma-separated artifacts to avoid, NO 'no ' prefixes)",
  "recommendedStrength": number (0.84-0.90 to create/add new subjects; 0.65-0.78 for scene transform; 0.38-0.55 for lighting/mood),
  "recommendedGuidance": number (between 7.0 and 8.5),
  "reasoning": "string (1 short sentence explaining parameter choice)"
}`;

const BLEND_SYSTEM_PROMPT = `You are a senior VFX compositor and photorealistic Photoshop retoucher.
The user copied a region from a source photo and placed it onto a target photo, and wrote an instruction on how they should blend.
IMPORTANT:
- NEVER mention filenames, the words "stamp", "mask", "cutout", "target image", or "amalgamation" in positivePrompt! Those meta-words cause Stable Diffusion to hallucinate masks or tattoos.
- Describe ONLY the realistic visual qualities (ambient lighting, skin/surface tone, soft shadows, clean edges).
- Choose "presetId":
  * "exact_blend": whenever the user asks for "no morphing", "exact", "retain facial structure", "preserve", or "smoothly replace/blend" (sets recommendedStrength to 0.0 so pure LAB color + multi-band pyramid blending keeps 100% original structure).
  * "natural_harmonize": when asking to subtly adapt lighting/pores/shadows (recommendedStrength 0.22).
  * "creative_adapt": when asking to restyle or creatively transform the pasted object (recommendedStrength 0.42).

Return ONLY valid JSON with these exact keys:
{
  "presetId": "exact_blend" | "natural_harmonize" | "creative_adapt",
  "positivePrompt": "string (12-30 words of pure photorealistic lighting/texture descriptors, zero meta words)",
  "negativePrompt": "string (comma-separated artifacts to avoid)",
  "recommendedStrength": number (0.0 for exact_blend, 0.18-0.28 for natural_harmonize, 0.35-0.50 for creative_adapt),
  "recommendedGuidance": number (between 6.0 and 8.0),
  "recommendedColorMatch": number (between 0.45 and 0.75),
  "recommendedFeatherPx": number (between 12 and 24),
  "reasoning": "string (1 short sentence explaining parameter choice)"
}`;

function clamp(val: number, min: number, max: number, fallback: number): number {
  if (typeof val !== "number" || Number.isNaN(val)) return fallback;
  return Math.min(max, Math.max(min, val));
}

function sanitizeNegativePrompt(
  llmNeg: unknown,
  positivePrompt: string,
  rawPrompt: string,
  fallbackNeg: string
): string {
  if (typeof llmNeg !== "string" || !llmNeg.trim()) return fallbackNeg;
  const positiveWords = new Set(
    `${rawPrompt} ${positivePrompt}`
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((w) => w.length >= 3)
  );
  const cleanedTokens = llmNeg
    .split(",")
    .map((t) => t.trim())
    .filter((t) => {
      if (!t || /^\s*no\b/i.test(t)) return false;
      const words = t.toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length >= 3);
      // Never allow Ollama to negate words the user actually requested in the scene
      return !words.some((w) => positiveWords.has(w));
    });

  return cleanedTokens.length >= 3 ? cleanedTokens.join(", ") : fallbackNeg;
}

function inferBlendPresetFromText(rawPrompt: string): {
  presetId: AutoPresetId;
  presetLabel: string;
  strength: number;
  guidance: number;
  steps: number;
  featherPx: number;
  colorMatch: number;
} {
  const p = rawPrompt.toLowerCase();
  const wantsExact =
    /no morph|exact|retain|preserve|unchanged|face|facial|smooth|replace/.test(p) &&
    !/restyle|stylize|cartoon|transform|creative/.test(p);
  const wantsCreative = /restyle|transform|creative|reimagine|paint|neon|cyber/.test(p);

  if (wantsExact) {
    return {
      presetId: "exact_blend",
      presetLabel: "Exact Seamless Blend (No Morphing)",
      strength: 0.0,
      guidance: 6.5,
      steps: 24,
      featherPx: 18,
      colorMatch: 0.65,
    };
  }
  if (wantsCreative) {
    return {
      presetId: "creative_adapt",
      presetLabel: "Creative AI Integration",
      strength: 0.42,
      guidance: 7.5,
      steps: 28,
      featherPx: 14,
      colorMatch: 0.45,
    };
  }
  return {
    presetId: "natural_harmonize",
    presetLabel: "Natural Lighting Harmonize",
    strength: 0.22,
    guidance: 6.5,
    steps: 24,
    featherPx: 16,
    colorMatch: 0.55,
  };
}

function inferInpaintPresetFromText(rawPrompt: string): {
  presetId: AutoPresetId;
  presetLabel: string;
  strength: number;
  guidance: number;
  steps: number;
  featherPx: number;
  colorMatch: number;
} {
  const p = rawPrompt.toLowerCase();
  const isObjectInsert =
    /\b(create|add|insert|put|place|draw|generate|moon|sun|person|human|man|woman|girl|boy|dog|cat|car|boat|tree|bird|flower|vase|teapot|building)\b/.test(
      p
    );

  if (isObjectInsert) {
    return {
      presetId: "realistic_replace",
      presetLabel: "Object / Subject Creation (High Detail)",
      strength: 0.96,
      guidance: 8.0,
      steps: 28,
      featherPx: 8,
      colorMatch: 0.45,
    };
  }
  if (/subtle|slight|tint|soften|brighten|darken|glow|shadow/.test(p)) {
    return {
      presetId: "subtle_retouch",
      presetLabel: "Subtle Lighting & Surface Retouch",
      strength: 0.62,
      guidance: 6.8,
      steps: 24,
      featherPx: 14,
      colorMatch: 0.5,
    };
  }
  if (/creative|fantasy|dramatic|surreal|vivid|artistic/.test(p)) {
    return {
      presetId: "creative_transform",
      presetLabel: "Creative Regional Transformation",
      strength: 0.94,
      guidance: 8.5,
      steps: 30,
      featherPx: 10,
      colorMatch: 0.45,
    };
  }
  return {
    presetId: "realistic_replace",
    presetLabel: "Realistic Object / Surface Replace",
    strength: 0.92,
    guidance: 7.8,
    steps: 28,
    featherPx: 10,
    colorMatch: 0.45,
  };
}

function inferWholeEditPresetFromText(rawPrompt: string): {
  presetId: AutoPresetId;
  presetLabel: string;
  minStrength: number;
  maxStrength: number;
  strength: number;
  guidance: number;
  steps: number;
} {
  const p = rawPrompt.toLowerCase();
  const wantsSubject =
    /\b(create|generate|add|insert|put|place|draw|make|replace|bring|show|standing|sitting|wearing|portrait|statue|sculpture|character|model|person|human|man|woman|girl|boy|dog|cat|bird|car|boat|ship|lighthouse|moon|flower)\b/.test(
      p
    ) && !/\b(lighting only|color grade|exposure only)\b/.test(p);

  if (wantsSubject) {
    return {
      presetId: "creative_transform",
      presetLabel: "Whole-Image Subject & Scene Generation",
      minStrength: 0.85,
      maxStrength: 0.94,
      strength: 0.86,
      guidance: 8.0,
      steps: 28,
    };
  }

  const wantsSceneTransform =
    /\b(transform|turn into|change to|reimagine|convert|cyberpunk|snow|winter|night|rain|cartoon|anime|watercolor|oil painting|fantasy|neon|beach|forest)\b/.test(
      p
    );

  if (wantsSceneTransform) {
    return {
      presetId: "creative_transform",
      presetLabel: "Whole-Image Scene Transform",
      minStrength: 0.65,
      maxStrength: 0.88,
      strength: 0.72,
      guidance: 7.5,
      steps: 26,
    };
  }

  return {
    presetId: "subtle_retouch",
    presetLabel: "Whole-Image Lighting & Mood Edit",
    minStrength: 0.35,
    maxStrength: 0.6,
    strength: 0.48,
    guidance: 7.4,
    steps: 26,
  };
}

function buildFallback(
  rawPrompt: string,
  model: string,
  mode: PromptEnhanceMode = "inpaint",
  warning?: string
): EnhancedPromptResult {
  const cleaned = rawPrompt.trim();
  if (mode === "reference_blend") {
    const preset = inferBlendPresetFromText(cleaned);
    return {
      positivePrompt:
        "photorealistic natural ambient lighting, matched skin and surface color temperature, soft contact shadows, seamless edge transition, sharp natural texture",
      negativePrompt: BLEND_NEGATIVE,
      presetId: preset.presetId,
      presetLabel: preset.presetLabel,
      recommendedStrength: preset.strength,
      recommendedGuidance: preset.guidance,
      recommendedSteps: preset.steps,
      recommendedFeatherPx: preset.featherPx,
      recommendedColorMatch: preset.colorMatch,
      reasoning:
        preset.presetId === "exact_blend"
          ? "Selected Exact Seamless Blend (LAB tone match + Multi-Band Pyramid) to preserve facial/object structure with zero morphing."
          : "Selected lighting-harmonized synthesis descriptors tailored to your blend prompt.",
      enhancedBy: "fallback",
      model,
      warning,
    };
  }
  if (mode === "whole_edit") {
    const whole = inferWholeEditPresetFromText(cleaned);
    return {
      positivePrompt: `${cleaned}, photorealistic, natural cohesive lighting, balanced exposure, sharp realistic detail`,
      negativePrompt: DEFAULT_NEGATIVE,
      presetId: whole.presetId,
      presetLabel: whole.presetLabel,
      recommendedStrength: whole.strength,
      recommendedGuidance: whole.guidance,
      recommendedSteps: whole.steps,
      recommendedFeatherPx: 12,
      recommendedColorMatch: 0.5,
      reasoning:
        whole.minStrength >= 0.85
          ? "Selected high Img2Img strength (0.86) so new subjects materialize cleanly without needing a painted mask."
          : "Selected full-image Img2Img strength to transform mood/scene while preserving layout.",
      enhancedBy: "fallback",
      model,
      warning,
    };
  }
  const preset = inferInpaintPresetFromText(cleaned);
  return {
    positivePrompt: `${cleaned}, photorealistic, natural ambient lighting, matching shadows and perspective, seamless edges, sharp realistic texture, high detail`,
    negativePrompt: DEFAULT_NEGATIVE,
    presetId: preset.presetId,
    presetLabel: preset.presetLabel,
    recommendedStrength: preset.strength,
    recommendedGuidance: preset.guidance,
    recommendedSteps: preset.steps,
    recommendedFeatherPx: preset.featherPx,
    recommendedColorMatch: preset.colorMatch,
    reasoning: "Applied photorealistic lighting and parameter preset based on your edit prompt.",
    enhancedBy: "fallback",
    model,
    warning,
  };
}

export async function checkOllamaHealth(
  ollamaUrl: string,
  targetModel: string,
  fetchImpl: typeof fetch = fetch
): Promise<OllamaHealth> {
  try {
    const res = await fetchImpl(`${ollamaUrl.replace(/\/$/, "")}/api/tags`, {
      signal: AbortSignal.timeout(3000),
    });
    if (!res.ok) {
      return {
        reachable: false,
        model: targetModel,
        modelAvailable: false,
        availableModels: [],
        error: `HTTP ${res.status}`,
      };
    }
    const data = (await res.json()) as { models?: Array<{ name: string }> };
    const names = (data.models || []).map((m) => m.name);
    const modelAvailable = names.some(
      (n) => n === targetModel || n.startsWith(`${targetModel}:`)
    );
    return {
      reachable: true,
      model: targetModel,
      modelAvailable,
      availableModels: names,
    };
  } catch (err) {
    return {
      reachable: false,
      model: targetModel,
      modelAvailable: false,
      availableModels: [],
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

export async function enhancePromptWithOllama(
  rawPrompt: string,
  options: EnhancePromptOptions = {}
): Promise<EnhancedPromptResult> {
  const ollamaUrl = (options.ollamaUrl || process.env.OLLAMA_URL || "http://127.0.0.1:11434").replace(
    /\/$/,
    ""
  );
  const model = options.model || process.env.OLLAMA_MODEL || "llama3.2";
  const timeoutMs = options.timeoutMs ?? Number(process.env.OLLAMA_TIMEOUT_MS || 60000);
  const mode: PromptEnhanceMode = options.mode || "inpaint";
  const fetchImpl = options.fetchImpl || fetch;

  const contextParts: string[] = [];
  if (options.regionCoveragePct) {
    contextParts.push(`Selected target area covers roughly ${options.regionCoveragePct.toFixed(1)}% of the canvas.`);
  }
  contextParts.push(
    mode === "reference_blend"
      ? `User blend instruction: "${rawPrompt.trim()}"`
      : mode === "whole_edit"
        ? `User whole-image edit request: "${rawPrompt.trim()}"`
        : `User edit request: "${rawPrompt.trim()}"`
  );
  const userMessage = contextParts.join("\n");

  const sysPrompt =
    mode === "reference_blend"
      ? BLEND_SYSTEM_PROMPT
      : mode === "whole_edit"
        ? WHOLE_EDIT_SYSTEM_PROMPT
        : SYSTEM_PROMPT;

  try {
    const response = await fetchImpl(`${ollamaUrl}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(timeoutMs),
      body: JSON.stringify({
        model,
        stream: false,
        format: "json",
        // Release Ollama's ~2GB VRAM right after prompting so 6GB GPU Diffusers runs fast
        keep_alive: 0,
        options: { temperature: 0.4 },
        messages: [
          { role: "system", content: sysPrompt },
          { role: "user", content: userMessage },
        ],
      }),
    });

    if (!response.ok) {
      const text = await response.text().catch(() => "");
      return buildFallback(
        rawPrompt,
        model,
        mode,
        `Ollama returned HTTP ${response.status}${text ? `: ${text.slice(0, 120)}` : ""}`
      );
    }

    const payload = (await response.json()) as {
      message?: { content?: string };
      response?: string;
    };
    const rawContent = payload.message?.content ?? payload.response ?? "";
    const jsonText = rawContent
      .replace(/^```json\s*/i, "")
      .replace(/^```\s*/i, "")
      .replace(/```$/i, "")
      .trim();

    const parsed = JSON.parse(jsonText) as Partial<EnhancedPromptResult>;
    if (!parsed.positivePrompt || typeof parsed.positivePrompt !== "string") {
      return buildFallback(rawPrompt, model, mode, "Ollama returned incomplete JSON; used fallback.");
    }

    // Strip accidental meta-words that trigger diffusion mask/tattoo hallucinations
    const sanitizedPositive = parsed.positivePrompt
      .replace(/\b(stamp|mask|cutout|target image|source image|amalgamation|existing scene'?s?)\b/gi, "")
      .replace(/\b\d+(\.\d+)?%\s+of\s+the\s+canvas\b/gi, "")
      .replace(/\S+\.(png|jpg|jpeg|webp|heic)\b/gi, "")
      .replace(/\s{2,}/g, " ")
      .replace(/^[,.\s]+/, "")
      .trim();

    if (mode === "reference_blend") {
      const inferred = inferBlendPresetFromText(rawPrompt);
      const exactRequested = inferred.presetId === "exact_blend";
      const chosenPresetId: AutoPresetId = exactRequested
        ? "exact_blend"
        : parsed.presetId === "exact_blend" ||
            parsed.presetId === "natural_harmonize" ||
            parsed.presetId === "creative_adapt"
          ? parsed.presetId
          : inferred.presetId;

      const labelMap: Record<string, string> = {
        exact_blend: "Exact Seamless Blend (No Morphing)",
        natural_harmonize: "Natural Lighting Harmonize",
        creative_adapt: "Creative AI Integration",
      };

      const recStrength =
        chosenPresetId === "exact_blend"
          ? 0.0
          : clamp(Number(parsed.recommendedStrength), 0.15, 0.55, inferred.strength);

      return {
        positivePrompt:
          sanitizedPositive ||
          "photorealistic natural ambient lighting, matched tone, soft contact shadow, clean blended edges",
        negativePrompt:
          typeof parsed.negativePrompt === "string" && parsed.negativePrompt.trim()
            ? parsed.negativePrompt.trim()
            : BLEND_NEGATIVE,
        presetId: chosenPresetId,
        presetLabel: labelMap[chosenPresetId] || inferred.presetLabel,
        recommendedStrength: recStrength,
        recommendedGuidance: clamp(Number(parsed.recommendedGuidance), 5.0, 9.0, inferred.guidance),
        recommendedSteps: inferred.steps,
        recommendedFeatherPx: clamp(
          Number(parsed.recommendedFeatherPx),
          8,
          30,
          inferred.featherPx
        ),
        recommendedColorMatch: clamp(
          Number(parsed.recommendedColorMatch),
          0.25,
          0.85,
          inferred.colorMatch
        ),
        reasoning:
          typeof parsed.reasoning === "string" && parsed.reasoning.trim()
            ? parsed.reasoning.trim()
            : "Tuned synthesis preset via Ollama Llama 3.2.",
        enhancedBy: "ollama",
        model,
      };
    }

    if (mode === "whole_edit") {
      const whole = inferWholeEditPresetFromText(rawPrompt);
      const pos = sanitizedPositive || rawPrompt.trim();
      return {
        positivePrompt: pos,
        negativePrompt: sanitizeNegativePrompt(parsed.negativePrompt, pos, rawPrompt, DEFAULT_NEGATIVE),
        presetId: whole.presetId,
        presetLabel: whole.presetLabel,
        recommendedStrength: clamp(
          Number(parsed.recommendedStrength),
          whole.minStrength,
          whole.maxStrength,
          whole.strength
        ),
        recommendedGuidance: clamp(Number(parsed.recommendedGuidance), 6.0, 10.0, whole.guidance),
        recommendedSteps: whole.steps,
        recommendedFeatherPx: 12,
        recommendedColorMatch: 0.5,
        reasoning:
          typeof parsed.reasoning === "string" && parsed.reasoning.trim()
            ? parsed.reasoning.trim()
            : "Tuned whole-image Img2Img preset via Ollama Llama 3.2.",
        enhancedBy: "ollama",
        model,
      };
    }

    const inferredInpaint = inferInpaintPresetFromText(rawPrompt);
    const posInpaint = sanitizedPositive || rawPrompt.trim();
    const sanitizedNegative = sanitizeNegativePrompt(
      parsed.negativePrompt,
      posInpaint,
      rawPrompt,
      DEFAULT_NEGATIVE
    );

    const minInpaintStr =
      inferredInpaint.presetLabel.includes("Object / Subject Creation") ? 0.90 : 0.45;

    return {
      positivePrompt: posInpaint,
      negativePrompt: sanitizedNegative,
      presetId: inferredInpaint.presetId,
      presetLabel: inferredInpaint.presetLabel,
      recommendedStrength: clamp(
        Number(parsed.recommendedStrength),
        minInpaintStr,
        0.98,
        inferredInpaint.strength
      ),
      recommendedGuidance: clamp(
        Number(parsed.recommendedGuidance),
        6.0,
        11.0,
        inferredInpaint.guidance
      ),
      recommendedSteps: inferredInpaint.steps,
      recommendedFeatherPx: inferredInpaint.featherPx,
      recommendedColorMatch: inferredInpaint.colorMatch,
      reasoning:
        typeof parsed.reasoning === "string" && parsed.reasoning.trim()
          ? parsed.reasoning.trim()
          : "Refined prompt via Ollama Llama 3.2 for realistic local synthesis.",
      enhancedBy: "ollama",
      model,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return buildFallback(rawPrompt, model, mode, `Ollama unavailable (${msg}); used fallback.`);
  }
}

export interface ScenePlanItem {
  sceneNumber: number;
  title: string;
  description: string;
  subjectAction?: string;
  narration: string;
  shotType?: string;
  cameraDirection: string;
  lighting?: string;
  colorGrade?: string;
  durationSec: number;
  mood: string;
  recommendedFantasize?: number;
  recommendedMotion?: number;
  recommendedGuidance?: number;
  recommendedStyle?: string;
}

export interface PlanScenesResult {
  scenes: ScenePlanItem[];
  enhancedBy: "ollama" | "fallback";
  model: string;
  warning?: string;
}

export interface VoiceModulationSuggestion {
  pitchShiftSemitones: number;
  speedFactor: number;
  reverb: number;
  reasoning: string;
  enhancedBy: "ollama" | "fallback";
  model: string;
  warning?: string;
}

const SCENE_PLANNING_SYSTEM_PROMPT = `You are an award-winning film director and cinematographer.
Break the user's story or plot into a sequence of rich, deeply detailed visual scenes like a YouTube cinematic short film, plus a compelling 1-sentence voiceover narration line for each scene.
For each scene "description", write a vivid director's brief (25-45 words) specifying:
- Subject/actor action, expression, and wardrobe
- Foreground, midground, and background depth layers
- Lighting, atmosphere, color grading, and 35mm cinema lens realism (NO meta-words like "scene 1" or "video of").

Return ONLY valid JSON with this exact structure:
{
  "scenes": [
    {
      "sceneNumber": 1,
      "title": "Short 2-4 word scene title",
      "description": "Detailed environment, foreground/midground/background depth, and atmosphere",
      "subjectAction": "Specific physical action/motion of the main subject or actors (e.g. walking, turning head, waves crashing)",
      "narration": "1 concise spoken narration sentence matching this scene",
      "shotType": "pick ONE exact value: Wide Establishing (24mm), Medium Portrait (50mm), Extreme Close-Up (85mm), Low-Angle Hero, Over-the-Shoulder, or Aerial Drone",
      "cameraDirection": "pick ONE exact value: Dolly In, Pull Back, Tracking Shot, Orbit Around Subject, Pan Left, Pan Right, Handheld Dynamic, or Static Tripod",
      "lighting": "pick ONE exact value: Golden Hour Rim Light, Neon Rain Reflections, Volumetric Fog, Dramatic Chiaroscuro, Moonlit Silhouette, or Soft Studio",
      "colorGrade": "pick ONE exact value: Teal & Orange Cinema, Warm Vintage Film, Cold Desaturated, Vibrant Anime, Moody Noir, or Pastel Dream",
      "durationSec": 4,
      "mood": "e.g. dramatic, serene, energetic, mysterious",
      "recommendedFantasize": number (0.15 for realistic documentary, 0.45 for cinematic drama, 0.85 for surreal/fantasy),
      "recommendedMotion": number (0.30 for calm/static, 0.65 for smooth camera, 0.90 for dynamic action),
      "recommendedGuidance": number (6.5 to 9.5),
      "recommendedStyle": "cinematic" | "documentary" | "fantasy" | "cyberpunk" | "noir" | "anime"
    }
  ]
}`;

const VOICE_MODULATION_SYSTEM_PROMPT = `You are an audio engineer and voice-acting director.
Given a character or voice modulation description (e.g. "feminine young", "aged wise wizard", "deep narrator in a cavern"), output audio DSP modulation parameters to transform a cloned base voice.

Return ONLY valid JSON with these exact keys:
{
  "pitchShiftSemitones": number (between -10 and 10; positive = higher/younger/feminine, negative = deeper/older/masculine),
  "speedFactor": number (between 0.7 and 1.4; >1.0 faster/energetic, <1.0 slower/aged),
  "reverb": number (between 0.0 and 0.8; 0.0 dry studio, 0.3 room, 0.7 large hall/cavern),
  "reasoning": "1 short sentence explaining the voice modulation choices"
}`;

function buildFallbackScenes(concept: string, numScenes: number, model: string, warning?: string): PlanScenesResult {
  const clean = concept.trim();
  const templates = [
    { title: "Opening Establishing Shot", cam: "slow wide pan", mood: "atmospheric", suffix: "wide establishing shot, golden hour cinematic lighting, gentle motion" },
    { title: "Subject Focus", cam: "smooth dolly in", mood: "immersive", suffix: "medium shot focusing on main subject, shallow depth of field, natural movement" },
    { title: "Dynamic Action", cam: "tracking shot", mood: "energetic", suffix: "dynamic motion, dramatic rim lighting, crisp photorealistic detail" },
    { title: "Closing Scene", cam: "slow pull back", mood: "resolved", suffix: "cinematic closing shot, soft ambient glow, smooth atmospheric motion" },
  ];
  const scenes: ScenePlanItem[] = [];
  for (let i = 0; i < numScenes; i++) {
    const t = templates[i % templates.length];
    scenes.push({
      sceneNumber: i + 1,
      title: t.title,
      description: `${clean}, ${t.suffix}`,
      narration: i === 0 ? `${clean}.` : `The story continues with ${t.title.toLowerCase()}.`,
      cameraDirection: t.cam,
      durationSec: 3,
      mood: t.mood,
    });
  }
  return { scenes, enhancedBy: "fallback", model, warning };
}

export async function planScenesWithOllama(
  concept: string,
  numScenes = 4,
  options: {
    ollamaUrl?: string;
    model?: string;
    timeoutMs?: number;
    fetchImpl?: typeof fetch;
    mediaContext?: string;
    fileDirections?: string;
    preferredStyle?: string;
  } = {}
): Promise<PlanScenesResult> {
  const ollamaUrl = (options.ollamaUrl || process.env.OLLAMA_URL || "http://127.0.0.1:11434").replace(/\/$/, "");
  const model = options.model || process.env.OLLAMA_MODEL || "llama3.2";
  const timeoutMs = options.timeoutMs ?? Number(process.env.OLLAMA_TIMEOUT_MS || 60000);
  const fetchImpl = options.fetchImpl || fetch;
  const count = Math.max(1, Math.round(numScenes));

  const userParts: string[] = [
    `Create exactly ${count} storyboard scenes for this plot/concept: "${concept.trim() || "Create a cohesive film from the uploaded media"}"`,
  ];
  if (options.preferredStyle && options.preferredStyle !== "auto") {
    userParts.push(`Required visual style mode for all scenes: "${options.preferredStyle}".`);
  }
  if (options.mediaContext?.trim()) {
    userParts.push(`Uploaded media & document context:\n${options.mediaContext.trim().slice(0, 6000)}`);
  }
  if (options.fileDirections?.trim()) {
    userParts.push(`Director instructions for how to use the uploaded files:\n"${options.fileDirections.trim()}"`);
  }

  try {
    const response = await fetchImpl(`${ollamaUrl}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(timeoutMs),
      body: JSON.stringify({
        model,
        stream: false,
        format: "json",
        keep_alive: 0,
        options: { temperature: 0.5 },
        messages: [
          { role: "system", content: SCENE_PLANNING_SYSTEM_PROMPT },
          { role: "user", content: userParts.join("\n\n") },
        ],
      }),
    });

    if (!response.ok) {
      return buildFallbackScenes(concept, count, model, `Ollama HTTP ${response.status}; used fallback.`);
    }

    const payload = (await response.json()) as { message?: { content?: string }; response?: string };
    const raw = (payload.message?.content ?? payload.response ?? "")
      .replace(/^```json\s*/i, "")
      .replace(/^```\s*/i, "")
      .replace(/```$/i, "")
      .trim();
    const parsed = JSON.parse(raw) as { scenes?: Array<Partial<ScenePlanItem>> };

    if (!Array.isArray(parsed.scenes) || parsed.scenes.length === 0) {
      return buildFallbackScenes(concept, count, model, "Ollama returned empty scenes; used fallback.");
    }

    const scenes: ScenePlanItem[] = parsed.scenes.map((s, idx) => ({
      sceneNumber: idx + 1,
      title: typeof s.title === "string" && s.title.trim() ? s.title.trim() : `Scene ${idx + 1}`,
      description:
        typeof s.description === "string" && s.description.trim()
          ? s.description.trim()
          : `${concept.trim()}, photorealistic cinematic motion`,
      narration:
        typeof s.narration === "string" && s.narration.trim()
          ? s.narration.trim()
          : `${s.title || `Scene ${idx + 1}`}.`,
      subjectAction:
        typeof s.subjectAction === "string" && s.subjectAction.trim()
          ? s.subjectAction.trim()
          : undefined,
      shotType:
        typeof s.shotType === "string" && s.shotType.trim()
          ? s.shotType.split("|")[0].trim()
          : "Wide Establishing (24mm)",
      cameraDirection:
        typeof s.cameraDirection === "string" && s.cameraDirection.trim()
          ? s.cameraDirection.split("|")[0].trim()
          : "Dolly In",
      lighting:
        typeof s.lighting === "string" && s.lighting.trim()
          ? s.lighting.split("|")[0].trim()
          : "Golden Hour Rim Light",
      colorGrade:
        typeof s.colorGrade === "string" && s.colorGrade.trim()
          ? s.colorGrade.split("|")[0].trim()
          : "Teal & Orange Cinema",
      durationSec: Math.max(1, Number(s.durationSec) || 3),
      mood: typeof s.mood === "string" && s.mood.trim() ? s.mood.trim() : "cinematic",
      recommendedFantasize: clamp(Number(s.recommendedFantasize), 0, 1, 0.35),
      recommendedMotion: clamp(Number(s.recommendedMotion), 0, 1, 0.6),
      recommendedGuidance: clamp(Number(s.recommendedGuidance), 4, 12, 7.5),
      recommendedStyle:
        typeof s.recommendedStyle === "string" && s.recommendedStyle.trim()
          ? s.recommendedStyle.trim()
          : "cinematic",
    }));

    return { scenes, enhancedBy: "ollama", model };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return buildFallbackScenes(concept, count, model, `Ollama unavailable (${msg}); used fallback.`);
  }
}

function buildFallbackVoiceModulation(
  desc: string,
  model: string,
  warning?: string
): VoiceModulationSuggestion {
  const d = desc.toLowerCase();
  let pitch = 0;
  let speed = 1.0;
  let reverb = 0.0;

  if (/\b(feminine|female|woman|girl|young|child|kid|high)\b/.test(d)) pitch += 3.5;
  if (/\b(child|kid|chipmunk|tiny)\b/.test(d)) pitch += 2.0;
  if (/\b(masculine|male|man|deep|bass|villain|monster|giant)\b/.test(d)) pitch -= 3.5;
  if (/\b(aged|old|elder|grandpa|grandma|ancient|wise)\b/.test(d)) {
    pitch -= 1.5;
    speed = 0.85;
  }
  if (/\b(fast|excited|energetic|urgent|nervous)\b/.test(d)) speed = 1.18;
  if (/\b(slow|calm|sleepy|tired|ominous)\b/.test(d)) speed = 0.85;
  if (/\b(cave|cavern|hall|echo|ghost|ethereal|cathedral|stadium)\b/.test(d)) reverb = 0.45;

  return {
    pitchShiftSemitones: clamp(pitch, -10, 10, 0),
    speedFactor: clamp(speed, 0.6, 1.5, 1.0),
    reverb: clamp(reverb, 0, 0.9, 0),
    reasoning: "Applied keyword-based pitch, speed, and reverb modulation preset.",
    enhancedBy: "fallback",
    model,
    warning,
  };
}

export async function suggestVoiceModulationWithOllama(
  characterDescription: string,
  options: { ollamaUrl?: string; model?: string; timeoutMs?: number; fetchImpl?: typeof fetch } = {}
): Promise<VoiceModulationSuggestion> {
  const ollamaUrl = (options.ollamaUrl || process.env.OLLAMA_URL || "http://127.0.0.1:11434").replace(/\/$/, "");
  const model = options.model || process.env.OLLAMA_MODEL || "llama3.2";
  const timeoutMs = options.timeoutMs ?? Number(process.env.OLLAMA_TIMEOUT_MS || 60000);
  const fetchImpl = options.fetchImpl || fetch;

  try {
    const response = await fetchImpl(`${ollamaUrl}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(timeoutMs),
      body: JSON.stringify({
        model,
        stream: false,
        format: "json",
        keep_alive: 0,
        options: { temperature: 0.3 },
        messages: [
          { role: "system", content: VOICE_MODULATION_SYSTEM_PROMPT },
          { role: "user", content: `Character voice target: "${characterDescription.trim()}"` },
        ],
      }),
    });

    if (!response.ok) {
      return buildFallbackVoiceModulation(characterDescription, model, `Ollama HTTP ${response.status}; used fallback.`);
    }

    const payload = (await response.json()) as { message?: { content?: string }; response?: string };
    const raw = (payload.message?.content ?? payload.response ?? "")
      .replace(/^```json\s*/i, "")
      .replace(/^```\s*/i, "")
      .replace(/```$/i, "")
      .trim();
    const parsed = JSON.parse(raw) as Partial<VoiceModulationSuggestion>;

    return {
      pitchShiftSemitones: clamp(Number(parsed.pitchShiftSemitones), -12, 12, 0),
      speedFactor: clamp(Number(parsed.speedFactor), 0.5, 2.0, 1.0),
      reverb: clamp(Number(parsed.reverb), 0.0, 1.0, 0.0),
      reasoning:
        typeof parsed.reasoning === "string" && parsed.reasoning.trim()
          ? parsed.reasoning.trim()
          : "Tuned voice modulation parameters via Llama 3.2.",
      enhancedBy: "ollama",
      model,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return buildFallbackVoiceModulation(characterDescription, model, `Ollama unavailable (${msg}); used fallback.`);
  }
}

export interface PodcastTurn {
  speaker: "Host A" | "Host B";
  text: string;
}

export async function generatePodcastScriptWithOllama(
  topic: string,
  options: { ollamaUrl?: string; model?: string; timeoutMs?: number; fetchImpl?: typeof fetch } = {}
): Promise<{ turns: PodcastTurn[]; enhancedBy: "ollama" | "fallback"; model: string }> {
  const ollamaUrl = (options.ollamaUrl || process.env.OLLAMA_URL || "http://127.0.0.1:11434").replace(/\/$/, "");
  const model = options.model || process.env.OLLAMA_MODEL || "llama3.2";
  const timeoutMs = options.timeoutMs ?? Number(process.env.OLLAMA_TIMEOUT_MS || 60000);
  const fetchImpl = options.fetchImpl || fetch;

  const sysPrompt = `You are a NotebookLM-style podcast producer.
Write a natural, engaging, human-sounding 6-turn conversation between "Host A" and "Host B" discussing the user's topic.
Use natural conversational phrasing, curiosity, and short punchy sentences (1-2 sentences per turn).

Return ONLY valid JSON:
{
  "turns": [
    { "speaker": "Host A", "text": "..." },
    { "speaker": "Host B", "text": "..." }
  ]
}`;

  try {
    const response = await fetchImpl(`${ollamaUrl}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(timeoutMs),
      body: JSON.stringify({
        model,
        stream: false,
        format: "json",
        keep_alive: 0,
        options: { temperature: 0.7 },
        messages: [
          { role: "system", content: sysPrompt },
          { role: "user", content: `Create a 6-turn podcast dialogue about: "${topic.trim()}"` },
        ],
      }),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = (await response.json()) as { message?: { content?: string }; response?: string };
    const raw = (payload.message?.content ?? payload.response ?? "")
      .replace(/^```json\s*/i, "")
      .replace(/^```\s*/i, "")
      .replace(/```$/i, "")
      .trim();
    const parsed = JSON.parse(raw) as { turns?: Array<{ speaker?: string; text?: string }> };
    if (!Array.isArray(parsed.turns) || parsed.turns.length === 0) throw new Error("Empty turns");
    const turns: PodcastTurn[] = parsed.turns
      .map((t, i): PodcastTurn => ({
        speaker: t.speaker?.toLowerCase().includes("b") || i % 2 === 1 ? "Host B" : "Host A",
        text: String(t.text || "").trim(),
      }))
      .filter((t) => t.text.length > 0);
    return { turns, enhancedBy: "ollama", model };
  } catch {
    const clean = topic.trim();
    return {
      turns: [
        { speaker: "Host A", text: `Hey everyone, welcome back! Today we are diving into ${clean}.` },
        { speaker: "Host B", text: `Oh, I have been waiting to unpack this. What stands out to you most about it?` },
        { speaker: "Host A", text: `Honestly, it is how all the pieces connect together in ways you do not expect at first.` },
        { speaker: "Host B", text: `Right! And once you see that pattern, the whole picture clicks into focus.` },
      ],
      enhancedBy: "fallback",
      model,
    };
  }
}

export {
  generateStampBlendParamsWithOllama,
  type StampBlendAssistInput,
  type StampBlendAssistResult,
} from "./ollamaBlendClient";

export {
  planSongWithOllama,
  type SongPlanInput,
  type SongPlanResult,
} from "./ollamaMusicClient";

// ── Llama 3.2 Scene Dialogue / Script Enhancement ──────────────────────────

export interface SceneDialogueEnhancementResult {
  /** Enhanced scene script with improved dialogue, interaction beats, and emotion cues. */
  enhancedScript: string;
  /** Short summary of changes Llama made. */
  changesSummary: string;
  /** Whether Llama enhanced it or the original was returned as-is. */
  enhancedBy: "ollama" | "fallback";
  model: string;
  warning?: string;
}

export interface SceneDialogueContext {
  sceneTitle?: string;
  mood?: string;
  characters?: string[];
}

export interface EnhanceSceneDialogueOptions {
  ollamaUrl?: string;
  model?: string;
  fetchImpl?: typeof fetch;
}

/**
 * Enhances a creator's raw scene script using Llama 3.2.
 *
 * The enhanced version adds:
 * - Realistic conversational flow and emotional beats
 * - Inter-character interaction cues (pauses, gestures, tone shifts)
 * - Mood-appropriate language and subtext
 * - Stage directions where useful
 *
 * The original creator intent is PRESERVED — Llama only enriches, never rewrites the core meaning.
 */
export async function enhanceSceneDialogueWithOllama(
  sceneScript: string,
  context: SceneDialogueContext = {},
  options: EnhanceSceneDialogueOptions = {}
): Promise<SceneDialogueEnhancementResult> {
  const ollamaUrl = options.ollamaUrl ?? "http://127.0.0.1:11434";
  const model = options.model ?? "llama3.2";
  const fetchFn = options.fetchImpl ?? fetch;

  const characterList =
    context.characters && context.characters.length > 0
      ? context.characters.join(", ")
      : "characters in the scene";

  const systemPrompt = `You are a professional screenplay writer and dialogue coach for "Nay's Imaginations Generative Studio".
Your job: Take the creator's raw scene script and enhance it with realistic, emotionally grounded dialogue and interaction.

STRICT RULES:
1. NEVER change the core story intent, plot points, or character relationships
2. ADD emotional beats, pauses, gestures, and tonal cues in brackets like [pauses] [softly] [with frustration]
3. Make dialogue sound natural — people interrupt, trail off, respond emotionally, not robotically
4. Keep the creator's exact words where possible; only refine phrasing for realism
5. Add a one-line stage direction before major emotional shifts
6. Return ONLY the enhanced script, then a line "---CHANGES---" followed by a 2-3 sentence summary

Mood context: ${context.mood || "not specified"}
Scene title: ${context.sceneTitle || "not specified"}
Characters: ${characterList}`;

  const userMessage = `Here is my scene script. Please enhance the dialogue while keeping my intent intact:\n\n${sceneScript}`;

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30000);

    const resp = await fetchFn(`${ollamaUrl}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, prompt: `${systemPrompt}\n\n${userMessage}`, stream: false }),
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (!resp.ok) throw new Error(`Ollama HTTP ${resp.status}`);
    const raw = (await resp.json()) as { response?: string; error?: string };
    if (raw.error) throw new Error(raw.error);

    const responseText = (raw.response ?? "").trim();
    const separatorIdx = responseText.indexOf("---CHANGES---");

    const enhancedScript =
      separatorIdx > -1
        ? responseText.slice(0, separatorIdx).trim()
        : responseText.trim();
    const changesSummary =
      separatorIdx > -1
        ? responseText.slice(separatorIdx + 13).trim()
        : "Dialogue enhanced with emotional beats and natural conversational flow.";

    return {
      enhancedScript: enhancedScript || sceneScript,
      changesSummary,
      enhancedBy: "ollama",
      model,
    };
  } catch (err) {
    return {
      enhancedScript: sceneScript,
      changesSummary: "Ollama unavailable — original script returned unchanged.",
      enhancedBy: "fallback",
      model: "fallback",
      warning: err instanceof Error ? err.message : String(err),
    };
  }
}
