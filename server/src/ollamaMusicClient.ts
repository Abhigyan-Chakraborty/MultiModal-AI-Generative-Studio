export interface SongPlanInput {
  prompt: string;
  mode: "auto" | "manual" | "hybrid";
  lyrics?: string;
  bpm?: number;
  musicalKey?: string;
  genre?: string;
  durationSec?: number;
}

export interface SongPlanResult {
  title: string;
  lyrics: string;
  bpm: number;
  musicalKey: string;
  genre: string;
  instrumentPrompt: string;
  vocalStyle: string;
  enhancedBy: "ollama" | "fallback";
  model: string;
}

const SONG_PLANNER_SYSTEM_PROMPT = `You are an expert music producer, lyricist, and arrangement director for an AI music synthesizer (MusicGen-Small + vocal cloning).
Respond ONLY with a valid JSON object matching this exact schema (no markdown, no extra commentary):
{
  "title": "short evocative song title",
  "lyrics": "structured lyrics with [Verse 1] and [Chorus] lines suitable for singing within the duration",
  "bpm": 112,
  "musicalKey": "C Major",
  "genre": "Ambient Pop",
  "instrumentPrompt": "detailed instrumental arrangement prompt describing instruments, rhythm, atmosphere, and production quality",
  "vocalStyle": "concise description of vocal delivery, tone, and phrasing"
}
Rules:
- Keep bpm as an integer between 50 and 200.
- If the user supplies explicit constraints (especially in manual or hybrid mode), honor those constraints faithfully.
- Keep instrumentPrompt vivid, musical, and free of any offensive content.`;

const GENRE_HINTS: Array<{ match: RegExp; genre: string; bpm: number; key: string }> = [
  { match: /\b(synthwave|retro|neon|80s|cyber)\b/i, genre: "Synthwave", bpm: 118, key: "D Minor" },
  { match: /\b(lo-?fi|chill|study|relax|cozy)\b/i, genre: "Lo-Fi Chill", bpm: 84, key: "F Major" },
  { match: /\b(folk|acoustic|guitar|campfire)\b/i, genre: "Acoustic Folk", bpm: 96, key: "G Major" },
  { match: /\b(orchestr|cinematic|epic|film|score|strings)\b/i, genre: "Cinematic Orchestral", bpm: 92, key: "D Minor" },
  { match: /\b(rock|electric|anthem|drums)\b/i, genre: "Rock", bpm: 126, key: "E Minor" },
  { match: /\b(jazz|sax|swing|blues|piano bar)\b/i, genre: "Jazz", bpm: 108, key: "F Major" },
  { match: /\b(pop|dance|upbeat|bright|summer)\b/i, genre: "Pop", bpm: 116, key: "C Major" },
];

function clampBpm(val: unknown, fallback: number): number {
  const n = typeof val === "number" ? val : Number(val);
  if (!Number.isFinite(n) || n <= 0) return fallback;
  return Math.max(50, Math.min(200, Math.round(n)));
}

function buildFallbackSongPlan(input: SongPlanInput, model: string): SongPlanResult {
  const cleanPrompt = input.prompt.trim();
  const hint = GENRE_HINTS.find((h) => h.match.test(cleanPrompt));

  const genre = input.genre?.trim() || hint?.genre || "Ambient Pop";
  const bpm = clampBpm(input.bpm, hint?.bpm ?? 112);
  const musicalKey = input.musicalKey?.trim() || hint?.key || "C Major";

  const words = cleanPrompt
    .split(/\s+/)
    .map((w) => w.replace(/[^a-zA-Z0-9'-]/g, ""))
    .filter((w) => w.length > 2);
  const motif = words.slice(0, 5).join(" ") || "quiet twilight sky";
  const fallbackLyrics =
    `[Verse 1]\nUnderneath the ${motif},\nSoft echoes shimmer as the night drifts by.\n` +
    `[Chorus]\nEvery heartbeat finds its melody,\nCarried gently on the evening breeze.`;

  const lyrics = input.lyrics?.trim() || fallbackLyrics;
  const titleWords = words.slice(0, 4).map((w) => w.charAt(0).toUpperCase() + w.slice(1));
  const title = titleWords.length > 0 ? titleWords.join(" ") : "Midnight Studio Reverie";

  return {
    title: title.slice(0, 60),
    lyrics,
    bpm,
    musicalKey,
    genre,
    instrumentPrompt: `${genre}, ${bpm} BPM, ${musicalKey}, ${cleanPrompt}, warm layered synths, clean percussion, balanced studio mix`,
    vocalStyle: "expressive, warm, natural studio vocal",
    enhancedBy: "fallback",
    model,
  };
}

export async function planSongWithOllama(
  input: SongPlanInput,
  options: {
    ollamaUrl?: string;
    model?: string;
    timeoutMs?: number;
    fetchImpl?: typeof fetch;
  } = {}
): Promise<SongPlanResult> {
  const ollamaUrl = (options.ollamaUrl || process.env.OLLAMA_URL || "http://127.0.0.1:11434").replace(/\/$/, "");
  const model = options.model || process.env.OLLAMA_MODEL || "llama3.2";
  const timeoutMs = options.timeoutMs ?? Number(process.env.OLLAMA_TIMEOUT_MS || 60000);
  const fetchImpl = options.fetchImpl || fetch;

  const fallback = buildFallbackSongPlan(input, model);
  const cleanPrompt = input.prompt.trim();
  const mode = input.mode === "manual" ? "manual" : input.mode === "hybrid" ? "hybrid" : "auto";

  const constraints: string[] = [
    `Mode: ${mode}`,
    `Creative prompt: "${cleanPrompt}"`,
  ];
  if (input.durationSec && Number.isFinite(input.durationSec)) {
    constraints.push(`Target duration: ${Math.round(input.durationSec)} seconds`);
  }
  if (input.genre?.trim()) {
    constraints.push(`Genre constraint: ${input.genre.trim()}`);
  }
  if (typeof input.bpm === "number" && Number.isFinite(input.bpm) && input.bpm > 0) {
    constraints.push(`BPM constraint: ${Math.round(input.bpm)}`);
  }
  if (input.musicalKey?.trim()) {
    constraints.push(`Musical key constraint: ${input.musicalKey.trim()}`);
  }
  if (input.lyrics?.trim()) {
    constraints.push(`User lyrics:\n${input.lyrics.trim()}`);
  }
  if (mode === "manual") {
    constraints.push("Preserve all user-provided lyrics, BPM, musicalKey, and genre faithfully; craft a cohesive instrumentPrompt and vocalStyle.");
  } else if (mode === "hybrid") {
    constraints.push("Keep explicit user constraints intact while creatively expanding missing arrangement and lyric details.");
  } else {
    constraints.push("Expand the prompt into a complete song plan with title, [Verse 1]/[Chorus] lyrics, BPM, musicalKey, genre, instrumentPrompt, and vocalStyle.");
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
        options: { temperature: mode === "manual" ? 0.35 : 0.65 },
        messages: [
          { role: "system", content: SONG_PLANNER_SYSTEM_PROMPT },
          { role: "user", content: constraints.join("\n") },
        ],
      }),
    });

    if (!response.ok) {
      return fallback;
    }

    const payload = (await response.json()) as {
      message?: { content?: string };
      response?: string;
    };
    const raw = (payload.message?.content ?? payload.response ?? "")
      .replace(/^```json\s*/i, "")
      .replace(/^```\s*/i, "")
      .replace(/```$/i, "")
      .trim();

    if (!raw) {
      return fallback;
    }

    const parsed = JSON.parse(raw) as Partial<SongPlanResult>;
    if (!parsed || typeof parsed !== "object") {
      return fallback;
    }

    const parsedTitle = typeof parsed.title === "string" && parsed.title.trim() ? parsed.title.trim() : fallback.title;
    const parsedLyrics = typeof parsed.lyrics === "string" && parsed.lyrics.trim() ? parsed.lyrics.trim() : fallback.lyrics;
    const parsedBpm = clampBpm(parsed.bpm, fallback.bpm);
    const parsedKey =
      typeof parsed.musicalKey === "string" && parsed.musicalKey.trim()
        ? parsed.musicalKey.trim()
        : fallback.musicalKey;
    const parsedGenre =
      typeof parsed.genre === "string" && parsed.genre.trim() ? parsed.genre.trim() : fallback.genre;
    const parsedInst =
      typeof parsed.instrumentPrompt === "string" && parsed.instrumentPrompt.trim()
        ? parsed.instrumentPrompt.trim()
        : fallback.instrumentPrompt;
    const parsedVocal =
      typeof parsed.vocalStyle === "string" && parsed.vocalStyle.trim()
        ? parsed.vocalStyle.trim()
        : fallback.vocalStyle;

    // Enforce explicit user constraints in manual & hybrid modes
    const finalLyrics =
      (mode === "manual" || mode === "hybrid") && input.lyrics?.trim()
        ? input.lyrics.trim()
        : parsedLyrics;
    const finalBpm =
      (mode === "manual" || mode === "hybrid") &&
      typeof input.bpm === "number" &&
      Number.isFinite(input.bpm) &&
      input.bpm > 0
        ? clampBpm(input.bpm, parsedBpm)
        : parsedBpm;
    const finalKey =
      (mode === "manual" || mode === "hybrid") && input.musicalKey?.trim()
        ? input.musicalKey.trim()
        : parsedKey;
    const finalGenre =
      (mode === "manual" || mode === "hybrid") && input.genre?.trim()
        ? input.genre.trim()
        : parsedGenre;

    return {
      title: parsedTitle.slice(0, 80),
      lyrics: finalLyrics,
      bpm: finalBpm,
      musicalKey: finalKey,
      genre: finalGenre,
      instrumentPrompt: parsedInst,
      vocalStyle: parsedVocal,
      enhancedBy: "ollama",
      model,
    };
  } catch {
    return fallback;
  }
}
