/**
 * Llama 3.2 client for voice dataset prompt enhancement.
 *
 * Takes a user's free-form description of their audio dataset and returns
 * structured training guidance: recommended epochs, learning rate, speaker
 * characteristics, and usage notes — all expressed in layman-friendly technical terms.
 */

export interface VoiceDatasetEnhancementResult {
  /** Short summary of what Llama understood about the dataset. */
  summary: string;
  /** Recommended epoch count with brief reasoning. */
  recommendedEpochs: number;
  /** Recommended learning rate with brief reasoning. */
  recommendedLr: number;
  /** Speaker characteristics extracted from the description. */
  speakerCharacteristics: string;
  /** Training tips & notes from Llama. */
  notes: string;
  /** Whether Llama enhanced it or the fallback was used. */
  enhancedBy: "ollama" | "fallback";
  /** Model name used (or "fallback"). */
  model: string;
  /** Optional warning (e.g. Ollama unreachable). */
  warning?: string;
}

export interface FileMeta {
  name: string;
  durationSec?: number;
}

export interface EnhanceVoiceDatasetOptions {
  ollamaUrl?: string;
  model?: string;
  fetchImpl?: typeof fetch;
}

/** Smart fallback that uses heuristics from the description to suggest sensible defaults. */
function fallbackEnhancement(description: string): VoiceDatasetEnhancementResult {
  const lower = description.toLowerCase();

  // Heuristic: noisy/outdoor → more epochs
  const isNoisy = /outdoor|noisy|noise|crowd|wind|reverb|echo/.test(lower);
  // Heuristic: many recordings → moderate epochs
  const fileCountMatch = /(\d+)\s*(recording|file|clip|sample)/.exec(lower);
  const fileCount = fileCountMatch ? parseInt(fileCountMatch[1], 10) : 1;
  const isMany = fileCount >= 5;

  let recommendedEpochs = 10;
  if (isNoisy) recommendedEpochs = 25;
  else if (isMany) recommendedEpochs = 15;

  const recommendedLr = isNoisy ? 0.0003 : 0.0005;

  return {
    summary: `Dataset: ${description.slice(0, 120)}${description.length > 120 ? "…" : ""}`,
    recommendedEpochs,
    recommendedLr,
    speakerCharacteristics: "Could not auto-detect (Ollama unavailable). Check manually.",
    notes: `Using heuristic defaults. ${
      isNoisy
        ? "Noisy environment detected → higher epochs (25) + lower LR (0.0003) for stability."
        : "Clean recording assumed → 10 epochs, LR 0.0005."
    }`,
    enhancedBy: "fallback",
    model: "fallback",
    warning: "Ollama was unreachable. Heuristic defaults applied.",
  };
}

/**
 * Calls Llama 3.2 (via Ollama) with the user's voice dataset description.
 * Returns structured training recommendations as JSON.
 */
export async function enhanceVoiceDatasetPromptWithOllama(
  description: string,
  filesMeta: FileMeta[],
  options: EnhanceVoiceDatasetOptions = {}
): Promise<VoiceDatasetEnhancementResult> {
  const ollamaUrl = options.ollamaUrl ?? "http://127.0.0.1:11434";
  const model = options.model ?? "llama3.2";
  const fetchFn = options.fetchImpl ?? fetch;

  const filesInfo =
    filesMeta.length > 0
      ? filesMeta
          .map((f) => `  - ${f.name}${f.durationSec != null ? ` (${f.durationSec.toFixed(1)}s)` : ""}`)
          .join("\n")
      : "  (no file metadata provided)";

  const systemPrompt = `You are a voice cloning expert assistant for "Nay's Imaginations Generative Studio".
Your job: analyze the user's audio dataset description and return ONLY a valid JSON object with these exact keys:
- "summary": string — 1-2 sentence summary of what you understood about the dataset
- "recommendedEpochs": number — integer 1–100, with reasoning in "notes"
- "recommendedLr": number — float between 0.0001 and 0.01
- "speakerCharacteristics": string — speaker gender, age estimate, accent, tone, recording quality
- "notes": string — 2–4 sentences of practical training tips for a layman

Epoch guidance (include brief reasoning in "notes"):
- Clean quiet indoor single-speaker: 10 epochs, LR 0.0005
- Slight background noise or varied indoor: 15–20 epochs, LR 0.0004
- Multiple varied recordings or outdoor/noisy: 25–35 epochs, LR 0.0003
- Heavy accent, very specific vocal style: 40–50 epochs, LR 0.0002

ALWAYS respond with ONLY the JSON object, no markdown, no explanation, no extra text.`;

  const userMessage = `Audio dataset description:
"${description}"

Files provided:
${filesInfo}

Return training recommendations as JSON.`;

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 25000);

    const resp = await fetchFn(`${ollamaUrl}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, prompt: `${systemPrompt}\n\n${userMessage}`, stream: false }),
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (!resp.ok) {
      throw new Error(`Ollama HTTP ${resp.status}`);
    }

    const raw = (await resp.json()) as { response?: string; error?: string };
    if (raw.error) throw new Error(raw.error);

    const responseText = (raw.response ?? "").trim();

    // Extract JSON — handle cases where model wraps it in markdown code fences
    const jsonMatch =
      responseText.match(/```(?:json)?\s*([\s\S]*?)```/) ||
      responseText.match(/(\{[\s\S]*\})/);

    if (!jsonMatch) {
      throw new Error("No JSON found in Llama response");
    }

    const parsed = JSON.parse(jsonMatch[1]) as Partial<VoiceDatasetEnhancementResult>;

    return {
      summary: String(parsed.summary ?? "Dataset analyzed."),
      recommendedEpochs: Number.isFinite(Number(parsed.recommendedEpochs))
        ? Math.min(100, Math.max(1, Math.round(Number(parsed.recommendedEpochs))))
        : 10,
      recommendedLr: Number.isFinite(Number(parsed.recommendedLr))
        ? Math.min(0.01, Math.max(0.0001, Number(parsed.recommendedLr)))
        : 0.0005,
      speakerCharacteristics: String(parsed.speakerCharacteristics ?? ""),
      notes: String(parsed.notes ?? ""),
      enhancedBy: "ollama",
      model,
    };
  } catch (err) {
    // Ollama unavailable or parse error — return heuristic fallback so the UI still works
    const fallback = fallbackEnhancement(description);
    if (err instanceof Error && !err.message.includes("fallback")) {
      fallback.warning = `Ollama error: ${err.message}. Heuristic defaults applied.`;
    }
    return fallback;
  }
}
