import type { AutoPresetId } from "./ollamaClient";

export interface StampBlendAssistInput {
  targetImageB64?: string;
  sourceStampB64?: string;
  prompt: string;
  regionCoveragePct?: number;
  targetContext?: string;
  stampContext?: string;
}

export interface StampBlendAssistResult {
  positivePrompt: string;
  negativePrompt: string;
  presetId: AutoPresetId;
  presetLabel: string;
  recommendedStrength: number;
  recommendedGuidance: number;
  recommendedSteps: number;
  recommendedFeatherPx: number;
  recommendedColorMatch: number;
  hasFaceHint?: boolean;
  reasoning: string;
  enhancedBy: "ollama" | "fallback";
  model: string;
  warning?: string;
}

const BLEND_NEGATIVE =
  "cutout sticker, hard outline, floating object, mismatched color temperature, double shadow, harsh seam, plastic look, blurry, artifacts";

const STAMP_BLEND_SYSTEM_PROMPT = `You are a senior VFX compositor and photorealistic editorial retoucher.
The user placed a foreground subject or object onto a target scene and wants seamless commercial-grade integration comparable to studio editorial compositing.
IMPORTANT RULES:
- NEVER mention filenames, canvas percentages, or meta-words like "stamp", "mask", "cutout", "target image", "source image", or "amalgamation" in positivePrompt!
- Preserve the foreground subject's identity, facial features, skin texture, and clothing texture; harmonize ONLY lighting, soft contact shadows, color temperature, and perimeter edges.
- Choose "presetId":
  * "exact_blend": whenever a person/face is present or the user asks for "no morph", "preserve", "retain", "exact", or "identity" (sets recommendedStrength to 0.0 so pure frequency-separated LAB + Laplacian + GAN refinement keeps 100% foreground identity).
  * "natural_harmonize": for non-face objects needing subtle ambient lighting/shadow harmonization (recommendedStrength 0.15-0.25).
  * "creative_adapt": only when the user explicitly requests restyling or creative transformation (recommendedStrength 0.35-0.45).

Return ONLY valid JSON with these exact keys:
{
  "presetId": "exact_blend" | "natural_harmonize" | "creative_adapt",
  "positivePrompt": "string (12-30 words of photorealistic lighting, shadow, and color-temperature descriptors; zero meta words)",
  "negativePrompt": "string (comma-separated artifacts to avoid, NO 'no ' prefixes)",
  "recommendedStrength": number (0.0 for exact_blend, 0.15-0.25 for natural_harmonize, 0.35-0.45 for creative_adapt),
  "recommendedGuidance": number (between 5.5 and 8.5),
  "recommendedSteps": number (between 20 and 32),
  "recommendedFeatherPx": number (between 10 and 24),
  "recommendedColorMatch": number (between 0.35 and 0.80),
  "reasoning": "string (1 short sentence explaining parameter choices)"
}`;

function parseFiniteNumber(val: unknown): number {
  if (typeof val === "number") {
    return Number.isFinite(val) ? val : Number.NaN;
  }
  if (typeof val === "string") {
    const trimmed = val.trim();
    if (!trimmed) return Number.NaN;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) ? parsed : Number.NaN;
  }
  return Number.NaN;
}

function clamp(val: unknown, min: number, max: number, fallback: number): number {
  const num = parseFiniteNumber(val);
  if (Number.isNaN(num)) return fallback;
  return Math.min(max, Math.max(min, num));
}

function extractJsonObject(rawContent: string): string {
  const trimmed = rawContent.trim();
  if (!trimmed) return "";

  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch && fenceMatch[1]) {
    const fencedInner = fenceMatch[1].trim();
    if (fencedInner.startsWith("{")) {
      return fencedInner;
    }
  }

  if (trimmed.startsWith("{") && trimmed.endsWith("}")) {
    return trimmed;
  }

  const start = trimmed.indexOf("{");
  if (start === -1) return trimmed;
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === "{") {
      depth++;
    } else if (ch === "}") {
      depth--;
      if (depth === 0) {
        return trimmed.slice(start, i + 1);
      }
    }
  }
  return trimmed;
}

function stripMetaWords(text: string): string {
  return text
    .replace(
      /\b(stamp|mask|cutout|target image|source image|amalgamation|existing scene'?s?)\b/gi,
      ""
    )
    .replace(/\b\d+(\.\d+)?%\s+of\s+the\s+canvas\b/gi, "")
    .replace(/\S+\.(png|jpg|jpeg|webp|heic)\b/gi, "")
    .replace(/\s{2,}/g, " ")
    .replace(/^[,.\s]+/, "")
    .trim();
}

function detectFaceHint(prompt: string, stampContext?: string, targetContext?: string): boolean {
  const combined = `${prompt} ${stampContext || ""} ${targetContext || ""}`.toLowerCase();
  return /\b(person|people|face|faces|portrait|headshot|man|woman|girl|boy|child|kid|human|smile|selfie|bride|groom|model|actor|character|head)\b/i.test(
    combined
  );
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
      const words = t
        .toLowerCase()
        .split(/[^a-z0-9]+/)
        .filter((w) => w.length >= 3);
      return !words.some((w) => positiveWords.has(w));
    });

  return cleanedTokens.length >= 3 ? cleanedTokens.join(", ") : fallbackNeg;
}

function inferStampPreset(
  rawPrompt: string,
  hasFaceHint: boolean,
  regionCoveragePct?: number
): {
  presetId: AutoPresetId;
  presetLabel: string;
  strength: number;
  guidance: number;
  steps: number;
  featherPx: number;
  colorMatch: number;
} {
  const p = rawPrompt.toLowerCase();
  const hasPreserveCues =
    /\b(no morph|no-morph|exact|retain|preserve|unchanged|identity|skin|clothing|smooth|replace)\b/i.test(
      p
    );
  const wantsCreative =
    /\b(restyle|stylize|transform|creative|reimagine|paint|neon|cyber|cartoon|anime)\b/i.test(p);

  const covFeather =
    typeof regionCoveragePct === "number" && Number.isFinite(regionCoveragePct)
      ? Math.round(clamp(12 + regionCoveragePct * 0.15, 12, 20, 16))
      : 16;

  if (hasFaceHint || hasPreserveCues) {
    return {
      presetId: "exact_blend",
      presetLabel: "Exact Identity Blend",
      strength: 0.0,
      guidance: 6.5,
      steps: 24,
      featherPx: covFeather,
      colorMatch: 0.68,
    };
  }
  if (wantsCreative) {
    return {
      presetId: "creative_adapt",
      presetLabel: "Creative AI Integration",
      strength: 0.4,
      guidance: 7.5,
      steps: 28,
      featherPx: 14,
      colorMatch: 0.45,
    };
  }
  return {
    presetId: "natural_harmonize",
    presetLabel: "Natural Harmonize",
    strength: 0.18,
    guidance: 6.5,
    steps: 24,
    featherPx: 14,
    colorMatch: 0.6,
  };
}

function buildBlendFallback(
  input: StampBlendAssistInput,
  model: string,
  hasFaceHint: boolean,
  warning?: string
): StampBlendAssistResult {
  const cleanPrompt = stripMetaWords(input.prompt.trim()) || input.prompt.trim();
  const inferred = inferStampPreset(cleanPrompt, hasFaceHint, input.regionCoveragePct);
  const cleanStamp = input.stampContext ? stripMetaWords(input.stampContext) : "";
  const cleanTarget = input.targetContext ? stripMetaWords(input.targetContext) : "";
  const contextCue = [cleanStamp, cleanTarget].filter(Boolean).join(", ");
  const positiveBase = contextCue ? `${cleanPrompt}, ${contextCue}` : cleanPrompt;

  return {
    positivePrompt: `${positiveBase}, natural matched lighting, soft contact shadows, seamless color temperature, photorealistic editorial integration`,
    negativePrompt: BLEND_NEGATIVE,
    presetId: inferred.presetId,
    presetLabel: inferred.presetLabel,
    recommendedStrength: inferred.strength,
    recommendedGuidance: inferred.guidance,
    recommendedSteps: inferred.steps,
    recommendedFeatherPx: inferred.featherPx,
    recommendedColorMatch: inferred.colorMatch,
    hasFaceHint,
    reasoning:
      inferred.presetId === "exact_blend"
        ? "Enforced Exact Identity Blend (strength 0.00) to preserve facial identity, skin, and clothing texture while harmonizing lighting, color temperature, and edges."
        : "Selected editorial lighting, contact shadow, and color-temperature harmonization parameters.",
    enhancedBy: "fallback",
    model,
    warning,
  };
}

export async function generateStampBlendParamsWithOllama(
  input: StampBlendAssistInput,
  options: {
    ollamaUrl?: string;
    model?: string;
    timeoutMs?: number;
    fetchImpl?: typeof fetch;
  } = {}
): Promise<StampBlendAssistResult> {
  const ollamaUrl = (
    options.ollamaUrl ||
    process.env.OLLAMA_URL ||
    "http://127.0.0.1:11434"
  ).replace(/\/$/, "");
  const model = options.model || process.env.OLLAMA_MODEL || "llama3.2";
  const timeoutMs = options.timeoutMs ?? Number(process.env.OLLAMA_TIMEOUT_MS || 60000);
  const fetchImpl = options.fetchImpl || fetch;

  const rawPrompt = input.prompt.trim();
  const hasFaceHint = detectFaceHint(rawPrompt, input.stampContext, input.targetContext);
  const inferred = inferStampPreset(rawPrompt, hasFaceHint, input.regionCoveragePct);

  // Never serialize raw base64 image payloads into the text-only Llama 3.2 chat message
  const contextLines: string[] = [];
  if (input.targetContext?.trim()) {
    contextLines.push(`Target scene context: ${stripMetaWords(input.targetContext.trim())}`);
  }
  if (input.stampContext?.trim()) {
    contextLines.push(`Foreground subject context: ${stripMetaWords(input.stampContext.trim())}`);
  }
  if (typeof input.regionCoveragePct === "number" && Number.isFinite(input.regionCoveragePct)) {
    contextLines.push(`Approximate placement coverage: ${input.regionCoveragePct.toFixed(1)}%`);
  }
  contextLines.push(
    `Attachments provided: target=${Boolean(input.targetImageB64)}, foreground=${Boolean(input.sourceStampB64)}, hasFaceHint=${hasFaceHint}`
  );
  contextLines.push(`User blend instruction: "${rawPrompt}"`);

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
        options: { temperature: 0.35 },
        messages: [
          { role: "system", content: STAMP_BLEND_SYSTEM_PROMPT },
          { role: "user", content: contextLines.join("\n") },
        ],
      }),
    });

    if (!response.ok) {
      const text = await response.text().catch(() => "");
      return buildBlendFallback(
        input,
        model,
        hasFaceHint,
        `Ollama returned HTTP ${response.status}${text ? `: ${text.slice(0, 120)}` : ""}`
      );
    }

    const payload = (await response.json()) as {
      message?: { content?: string };
      response?: string;
    };
    const rawContent = payload.message?.content ?? payload.response ?? "";
    const jsonText = extractJsonObject(rawContent);

    const parsed = JSON.parse(jsonText) as Partial<StampBlendAssistResult>;
    if (!parsed.positivePrompt || typeof parsed.positivePrompt !== "string") {
      return buildBlendFallback(
        input,
        model,
        hasFaceHint,
        "Ollama returned incomplete JSON; used fallback."
      );
    }

    const sanitizedPositive =
      stripMetaWords(parsed.positivePrompt) ||
      "natural matched lighting, soft contact shadows, seamless color temperature, photorealistic editorial integration";

    const forceExact = inferred.presetId === "exact_blend" || hasFaceHint;
    const chosenPresetId: AutoPresetId = forceExact
      ? "exact_blend"
      : parsed.presetId === "exact_blend" ||
          parsed.presetId === "natural_harmonize" ||
          parsed.presetId === "creative_adapt"
        ? parsed.presetId
        : inferred.presetId;

    const labelMap: Record<string, string> = {
      exact_blend: "Exact Identity Blend",
      natural_harmonize: "Natural Harmonize",
      creative_adapt: "Creative AI Integration",
    };

    const recommendedStrength =
      chosenPresetId === "exact_blend"
        ? 0.0
        : clamp(parsed.recommendedStrength, 0.1, 0.55, inferred.strength);

    return {
      positivePrompt: sanitizedPositive,
      negativePrompt: sanitizeNegativePrompt(
        parsed.negativePrompt,
        sanitizedPositive,
        rawPrompt,
        BLEND_NEGATIVE
      ),
      presetId: chosenPresetId,
      presetLabel: labelMap[chosenPresetId] || inferred.presetLabel,
      recommendedStrength,
      recommendedGuidance: clamp(
        parsed.recommendedGuidance,
        5.0,
        9.5,
        inferred.guidance
      ),
      recommendedSteps: Math.round(
        clamp(parsed.recommendedSteps, 16, 40, inferred.steps)
      ),
      recommendedFeatherPx: Math.round(
        clamp(parsed.recommendedFeatherPx, 6, 32, inferred.featherPx)
      ),
      recommendedColorMatch: clamp(
        parsed.recommendedColorMatch,
        0.25,
        0.85,
        inferred.colorMatch
      ),
      hasFaceHint,
      reasoning:
        typeof parsed.reasoning === "string" && parsed.reasoning.trim()
          ? stripMetaWords(parsed.reasoning.trim()) || parsed.reasoning.trim()
          : "Tuned editorial stamp-blend parameters via Ollama Llama 3.2.",
      enhancedBy: "ollama",
      model,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return buildBlendFallback(
      input,
      model,
      hasFaceHint,
      `Ollama unavailable (${msg}); used fallback.`
    );
  }
}
