/**
 * Ollama Llama 3.2 — Full Song & Chord Progression Auto-Enhancer
 *
 * Takes the user's main song plot/prompt, any extra user notes (superimposed
 * seamlessly onto the plot), anchor key, chords, and current settings, and
 * returns a complete, ready-to-auto-populate parameter set:
 *   - optimizedChords, suggestedScale, songStructure
 *   - riffIdeas, riffDirections (synchronized with the overall plot)
 *   - title, instrumentPrompt, vocalStyle, lyrics
 *   - recommendedBpm, recommendedGenre, recommendedDurationSec
 *   - recommendedSteps, recommendedShift, recommendedGuidance
 */

const OLLAMA_URL = process.env.OLLAMA_URL ?? 'http://127.0.0.1:11434';
const OLLAMA_MODEL = process.env.OLLAMA_MODEL ?? 'llama3.2';
const TIMEOUT_MS = 35_000;

export interface ChordOptimizeInput {
  anchorKey: string;
  currentChords: string[];
  mood?: string;              // Extra user instructions superimposed onto overall plot
  genre?: string;
  songPrompt?: string;
  songStructure?: string;
  allowRiffs?: boolean;
  bpm?: number;
  durationSec?: number;
  inferenceSteps?: number;
}

export interface ChordOptimizeResult {
  optimizedChords: string[];
  explanation: string;
  suggestedScale: string;
  songStructure: string;
  riffIdeas: string[];
  riffDirections: string;
  title: string;
  instrumentPrompt: string;
  vocalStyle: string;
  lyrics: string;
  recommendedBpm: number;
  recommendedGenre: string;
  recommendedDurationSec: number;
  recommendedSteps: number;
  recommendedShift: number;
  recommendedGuidance: number;
  enhancedBy: 'ollama' | 'fallback';
  model?: string;
  warning?: string;
}

const DIATONIC_MAP: Record<string, string[]> = {
  'C Major':    ['C','Dm','Em','F','G','Am','Bdim'],
  'A Minor':    ['Am','Bdim','C','Dm','Em','F','G'],
  'G Major':    ['G','Am','Bm','C','D','Em','F#dim'],
  'E Minor':    ['Em','F#dim','G','Am','Bm','C','D'],
  'D Major':    ['D','Em','F#m','G','A','Bm','C#dim'],
  'B Minor':    ['Bm','C#dim','D','Em','F#m','G','A'],
  'F Major':    ['F','Gm','Am','Bb','C','Dm','Edim'],
  'D Minor':    ['Dm','Edim','F','Gm','Am','Bb','C'],
  'A Major':    ['A','Bm','C#m','D','E','F#m','G#dim'],
  'F# Minor':   ['F#m','G#dim','A','Bm','C#m','D','E'],
  'Bb Major':   ['Bb','Cm','Dm','Eb','F','Gm','Adim'],
  'G Minor':    ['Gm','Adim','Bb','Cm','Dm','Eb','F'],
  'Eb Major':   ['Eb','Fm','Gm','Ab','Bb','Cm','Ddim'],
  'C Minor':    ['Cm','Ddim','Eb','Fm','Gm','Ab','Bb'],
};

function fallbackOptimize(input: ChordOptimizeInput): ChordOptimizeResult {
  const diatonic = DIATONIC_MAP[input.anchorKey] ?? DIATONIC_MAP['A Minor']!;
  const isMinor = input.anchorKey.toLowerCase().includes('minor');
  const prog = isMinor
    ? [diatonic[0]!, diatonic[5]!, diatonic[2]!, diatonic[6]!]
    : [diatonic[0]!, diatonic[4]!, diatonic[5]!, diatonic[3]!];

  const riff = input.allowRiffs !== false
    ? [
        `Open with a gentle arpeggio on ${prog[0]} setting the scene`,
        `Build energy with a ${diatonic[2]} passing chord into the chorus`,
      ]
    : [];

  const bpm = input.bpm ?? (isMinor ? 108 : 118);
  const dur = input.durationSec ?? 30;
  const struct = input.songStructure || '[Intro] -> [Verse 1] -> [Chorus] -> [Bridge] -> [Outro]';

  return {
    optimizedChords: prog,
    explanation: `Diatonic progression in ${input.anchorKey} aligned with your plot.`,
    suggestedScale: input.anchorKey,
    songStructure: struct,
    riffIdeas: riff,
    riffDirections: riff.join(' '),
    title: 'Untitled Composition',
    instrumentPrompt: `${input.genre || 'Ambient Pop'} arrangement with warm pads, bassline, and melodic lead`,
    vocalStyle: 'Expressive, clear lead vocal matching the harmonic arc',
    lyrics: `[Intro]\n\n[Verse 1]\n${input.songPrompt || 'Walking through the city lights tonight'}\n\n[Chorus]\nEvery melody rises in the air`,
    recommendedBpm: bpm,
    recommendedGenre: input.genre || 'Ambient Pop',
    recommendedDurationSec: dur,
    recommendedSteps: input.inferenceSteps ?? 28,
    recommendedShift: 3.0,
    recommendedGuidance: 7.0,
    enhancedBy: 'fallback',
    warning: 'Ollama unavailable — used built-in diatonic fallback.',
  };
}

export async function optimizeChordsWithOllama(
  input: ChordOptimizeInput,
): Promise<ChordOptimizeResult> {
  const systemPrompt = `You are an elite music producer, arranger, and music theory expert (Lydia 3.5 Pro / Suno v4 caliber).
Given a user's main song plot/prompt, any extra instructions (superimpose these seamlessly onto the overall plot), musical key, and current parameters, you MUST design and return ALL production parameters so the UI can auto-populate every field automatically:
1. Keep the main scale as the harmonic anchor while composing a memorable, harmonious chord progression.
2. Synchronize riffIdeas and riffDirections directly with the overall plot of the music scene and any extra user notes.
3. Recommend realistic production parameters:
   - recommendedBpm (40-220)
   - recommendedDurationSec (15-180 based on structure/lyrics)
   - recommendedSteps (24-48 for studio SFT clarity & rich harmonic detail)
   - recommendedShift (2.5-3.5, default 3.0)
   - recommendedGuidance (5.5-8.5, default 7.0)
4. Write complete, singable section-tagged lyrics matching the songStructure and plot.
Respond ONLY with valid JSON matching this exact schema:
{
  "title": "...",
  "optimizedChords": ["Am","F","C","G"],
  "suggestedScale": "A Minor",
  "songStructure": "[Intro] -> [Verse 1] -> [Chorus] -> [Bridge] -> [Outro]",
  "instrumentPrompt": "...",
  "vocalStyle": "...",
  "lyrics": "[Intro]\\n...\\n[Verse 1]\\n...\\n[Chorus]\\n...",
  "riffIdeas": ["...", "..."],
  "riffDirections": "...",
  "explanation": "...",
  "recommendedBpm": 116,
  "recommendedGenre": "Synthwave",
  "recommendedDurationSec": 45,
  "recommendedSteps": 28,
  "recommendedShift": 3.0,
  "recommendedGuidance": 7.0
}`;

  const userMsg = `Main Song Plot / Prompt: ${input.songPrompt ?? 'Melodic modern track'}
Extra User Instructions (superimpose onto overall plot): ${input.mood ?? 'none'}
Desired Structure: ${input.songStructure ?? 'auto'}
Anchor Key: ${input.anchorKey}
Current Chords: ${input.currentChords.length ? input.currentChords.join(', ') : 'auto'}
Genre: ${input.genre ?? 'auto'}
Current BPM: ${input.bpm ?? 'auto'}
Current Duration: ${input.durationSec ?? 'auto'}s
Allow Riffs: ${input.allowRiffs !== false ? 'yes' : 'no'}

Return the complete JSON parameter set to auto-populate all song generation fields.`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);

  try {
    const response = await fetch(`${OLLAMA_URL}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal as any,
      body: JSON.stringify({
        model: OLLAMA_MODEL,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user',   content: userMsg },
        ],
        stream: false,
        format: 'json',
      }),
    });

    clearTimeout(timer);
    if (!response.ok) throw new Error(`Ollama HTTP ${response.status}`);

    const data = await response.json() as any;
    const raw: string = data?.message?.content ?? data?.content ?? '{}';
    const parsed = JSON.parse(raw);

    const chords: string[] = Array.isArray(parsed.optimizedChords)
      ? parsed.optimizedChords.map(String).filter(Boolean)
      : [];
    if (chords.length === 0) throw new Error('Empty chord list from Ollama');

    const fb = fallbackOptimize(input);
    const riffIdeas = Array.isArray(parsed.riffIdeas) && parsed.riffIdeas.length > 0
      ? parsed.riffIdeas.map(String).filter(Boolean)
      : fb.riffIdeas;
    const rawRiffDir = String(parsed.riffDirections ?? '').trim();
    const riffDirections = rawRiffDir.length >= 12 ? rawRiffDir : (riffIdeas.join(', ') || fb.riffDirections);
    const rawTitle = String(parsed.title ?? '').trim();
    const rawInst = String(parsed.instrumentPrompt ?? '').trim();
    const rawVocal = String(parsed.vocalStyle ?? '').trim();
    const rawLyrics = String(parsed.lyrics ?? '').trim();
    const rawExp = String(parsed.explanation ?? '').trim();
    const clamp = (v: any, min: number, max: number, d: number) => {
      const n = Number(v);
      return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : d;
    };

    return {
      optimizedChords: chords,
      explanation: rawExp.length >= 10 ? rawExp : fb.explanation,
      suggestedScale: String(parsed.suggestedScale ?? input.anchorKey).trim() || fb.suggestedScale,
      songStructure: String(parsed.songStructure ?? input.songStructure ?? fb.songStructure).trim() || fb.songStructure,
      riffIdeas,
      riffDirections,
      title: rawTitle.length >= 2 ? rawTitle : fb.title,
      instrumentPrompt: rawInst.length >= 12 ? rawInst : fb.instrumentPrompt,
      vocalStyle: rawVocal.length >= 8 ? rawVocal : fb.vocalStyle,
      lyrics: rawLyrics.length >= 24 ? rawLyrics : fb.lyrics,
      recommendedBpm: Math.round(clamp(parsed.recommendedBpm, 40, 240, input.bpm ?? 116)),
      recommendedGenre: String(parsed.recommendedGenre ?? input.genre ?? fb.recommendedGenre).trim() || fb.recommendedGenre,
      recommendedDurationSec: Math.round(clamp(parsed.recommendedDurationSec, 5, 600, input.durationSec ?? 30)),
      recommendedSteps: Math.round(clamp(parsed.recommendedSteps, 16, 60, input.inferenceSteps ?? 24)),
      recommendedShift: Number(clamp(parsed.recommendedShift, 1.0, 5.0, 3.0).toFixed(1)),
      recommendedGuidance: Number(clamp(parsed.recommendedGuidance, 3.5, 15.0, 7.0).toFixed(1)),
      enhancedBy: 'ollama',
      model: OLLAMA_MODEL,
    };
  } catch (err: any) {
    clearTimeout(timer);
    console.warn('[ollamaChordClient] Ollama unavailable, using fallback:', err?.message ?? err);
    return fallbackOptimize(input);
  }
}
