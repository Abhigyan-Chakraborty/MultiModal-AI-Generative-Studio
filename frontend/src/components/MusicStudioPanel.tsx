import React, { useEffect, useRef, useState } from "react";
import {
  Download,
  FileAudio,
  Film,
  Loader2,
  Mic2,
  Music,
  Plus,
  Sliders,
  Sparkles,
  Wand2,
  X,
} from "lucide-react";
import {
  AceStepJobStatus,
  AceStepQuality,
  AceStepSongRequest,
  AceStepSongResponse,
  ChordOptimizeResponse,
  MusicGenerateResponse,
  MusicJobStatus,
  MusicMode,
  MusicPlanResponse,
  MusicVariant,
  SongEngine,
  VoiceProfile,
} from "../types";

export interface MusicStudioPanelProps {
  profiles: VoiceProfile[];
  onSendAudioToStoryboard: (audioDataUrl: string) => void;
  onError?: (msg: string | null) => void;
}

const MUSICAL_KEYS = [
  "C Major",
  "A Minor",
  "G Major",
  "E Minor",
  "F Major",
  "D Minor",
  "D Major",
  "B Minor",
  "Bb Major",
  "G Minor",
  "Eb Major",
  "C Minor",
  "A Major",
  "F# Minor",
  "D Dorian",
  "E Phrygian",
  "F Lydian",
  "G Mixolydian",
  "E Blues",
  "A Harmonic Minor",
];

const GENRES = [
  "Ambient Pop",
  "Pop",
  "Synthwave",
  "Lo-Fi Chill",
  "Acoustic Folk",
  "Cinematic Orchestral",
  "Rock",
  "Jazz",
];

const QUALITY_OPTIONS: Array<{ id: AceStepQuality; label: string; hint: string; steps: number }> = [
  { id: "draft", label: "Draft (16 steps)", hint: "Fastest SFT preview (8 if Turbo)", steps: 16 },
  { id: "balanced", label: "Balanced (24 steps)", hint: "Recommended SFT + CFG", steps: 24 },
  { id: "high", label: "High (32 steps)", hint: "Studio quality SFT", steps: 32 },
  { id: "ultra", label: "Ultra (45 steps)", hint: "Finest bfloat16 SFT detail", steps: 45 },
];

export const MusicStudioPanel: React.FC<MusicStudioPanelProps> = ({
  profiles,
  onSendAudioToStoryboard,
  onError,
}) => {
  const [engine, setEngine] = useState<SongEngine>("acestep");
  const [mode, setMode] = useState<MusicMode>("auto");
  const [variant, setVariant] = useState<MusicVariant>("full_song");
  const [quality, setQuality] = useState<AceStepQuality>("balanced");
  const [prompt, setPrompt] = useState<string>(
    "Dreamy twilight synth-pop anthem with warm analog pads and uplifting chorus"
  );
  const [title, setTitle] = useState<string>("");
  const [lyrics, setLyrics] = useState<string>(
    "[Verse 1]\nUnderneath the quiet purple sky,\nColors drift and softly pass us by.\n[Chorus]\nEvery heartbeat finds a melody,\nCarried gently on the evening breeze."
  );
  const [bpm, setBpm] = useState<number>(112);
  const [musicalKey, setMusicalKey] = useState<string>("C Major");
  const [genre, setGenre] = useState<string>("Ambient Pop");
  const [durationSec, setDurationSec] = useState<number>(30);
  const [voiceProfileId, setVoiceProfileId] = useState<string>(
    profiles[0]?.id || ""
  );
  const [instrumentPrompt, setInstrumentPrompt] = useState<string>("");
  const [vocalStyle, setVocalStyle] = useState<string>("");
  const [planSource, setPlanSource] = useState<"ollama" | "fallback" | null>(null);

  // Chord progression & Riff controls
  const [chordProg, setChordProg] = useState<string[]>(["C", "G", "Am", "F"]);
  const [newChordInput, setNewChordInput] = useState<string>("");
  const [allowRiffs, setAllowRiffs] = useState<boolean>(true);
  const [chordMood, setChordMood] = useState<string>("");
  const [songStructure, setSongStructure] = useState<string>("[Intro] -> [Verse 1] -> [Chorus] -> [Bridge] -> [Outro]");
  const [riffDirections, setRiffDirections] = useState<string>("");
  const [inferenceSteps, setInferenceSteps] = useState<number>(24);
  const [shift, setShift] = useState<number>(3.0);
  const [guidanceScale, setGuidanceScale] = useState<number>(7.0);
  const [includeStems, setIncludeStems] = useState<boolean>(true);
  const [optimizingChords, setOptimizingChords] = useState<boolean>(false);
  const [chordAdvice, setChordAdvice] = useState<ChordOptimizeResponse | null>(null);

  const [planning, setPlanning] = useState<boolean>(false);
  const [generating, setGenerating] = useState<boolean>(false);
  const [jobProgress, setJobProgress] = useState<number>(0);
  const [jobStage, setJobStage] = useState<string>("");
  const [result, setResult] = useState<MusicGenerateResponse | null>(null);
  const [aceStepMeta, setAceStepMeta] = useState<{
    model?: string;
    dtype?: string;
    chordFragment?: string;
    lrcTimestamps?: string | null;
  } | null>(null);

  const pollTimerRef = useRef<number | null>(null);
  const userPickedVoiceRef = useRef<boolean>(false);

  useEffect(() => {
    if (profiles.length > 0 && !userPickedVoiceRef.current && (!voiceProfileId || voiceProfileId.startsWith("neural:"))) {
      setVoiceProfileId(profiles[0].id);
    } else if (
      voiceProfileId &&
      !voiceProfileId.startsWith("neural:") &&
      !profiles.some((p) => p.id === voiceProfileId)
    ) {
      setVoiceProfileId(profiles[0]?.id || "");
    }
  }, [profiles, voiceProfileId]);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, []);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const handleAddChord = () => {
    const trimmed = newChordInput.trim();
    if (!trimmed) return;
    setChordProg((prev) => [...prev, trimmed]);
    setNewChordInput("");
  };

  const handleRemoveChord = (idx: number) => {
    setChordProg((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleUpdateChord = (idx: number, val: string) => {
    setChordProg((prev) => prev.map((c, i) => (i === idx ? val : c)));
  };

  const handleInsertLyricTag = (tag: string) => {
    setLyrics((prev) => (prev.trim() ? `${prev.trimEnd()}\n${tag}\n` : `${tag}\n`));
  };

  const handleOptimizeChords = async () => {
    setOptimizingChords(true);
    onError?.(null);
    try {
      const resp = await fetch("/api/optimize-chords", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          anchorKey: musicalKey,
          currentChords: chordProg.filter((c) => c.trim().length > 0),
          mood: chordMood.trim() || undefined,
          genre,
          songPrompt: prompt.trim() || undefined,
          songStructure: songStructure.trim() || undefined,
          allowRiffs,
          bpm,
          durationSec,
          inferenceSteps,
        }),
      });
      const data = (await resp.json()) as ChordOptimizeResponse & { error?: string };
      if (!resp.ok) {
        throw new Error(data.error || "Chord optimization failed.");
      }
      // Auto-populate ALL fields directly from Llama 3.2 response
      if (Array.isArray(data.optimizedChords) && data.optimizedChords.length > 0) {
        setChordProg(data.optimizedChords);
      }
      if (data.songStructure) setSongStructure(data.songStructure);
      if (data.riffDirections) {
        setRiffDirections(data.riffDirections);
      } else if (Array.isArray(data.riffIdeas) && data.riffIdeas.length > 0) {
        setRiffDirections(data.riffIdeas.join(" "));
      }
      if (data.title) setTitle(data.title);
      if (data.instrumentPrompt) setInstrumentPrompt(data.instrumentPrompt);
      if (data.vocalStyle) setVocalStyle(data.vocalStyle);
      if (data.lyrics) setLyrics(data.lyrics);
      if (typeof data.recommendedBpm === "number") setBpm(data.recommendedBpm);
      if (typeof data.recommendedDurationSec === "number") setDurationSec(data.recommendedDurationSec);
      if (typeof data.recommendedSteps === "number") setInferenceSteps(data.recommendedSteps);
      if (typeof data.recommendedShift === "number") setShift(data.recommendedShift);
      if (typeof data.recommendedGuidance === "number") setGuidanceScale(data.recommendedGuidance);
      if (data.recommendedGenre && GENRES.includes(data.recommendedGenre)) setGenre(data.recommendedGenre);
      if (data.suggestedScale && MUSICAL_KEYS.includes(data.suggestedScale)) setMusicalKey(data.suggestedScale);
      setPlanSource(data.enhancedBy);
      setChordAdvice(data);
    } catch (err) {
      onError?.(err instanceof Error ? err.message : "Chord optimization failed.");
    } finally {
      setOptimizingChords(false);
    }
  };

  const handlePlanSong = async () => {
    if (!prompt.trim()) {
      onError?.("Enter a musical idea or prompt before planning.");
      return;
    }
    setPlanning(true);
    onError?.(null);
    try {
      const resp = await fetch("/api/music-plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prompt.trim(),
          mode,
          lyrics: mode !== "auto" && lyrics.trim() ? lyrics : undefined,
          bpm: mode !== "auto" ? bpm : undefined,
          musicalKey: mode !== "auto" ? musicalKey : undefined,
          genre: mode !== "auto" ? genre : undefined,
          durationSec: Math.min(60, Math.max(2, durationSec)),
        }),
      });
      const data = (await resp.json()) as MusicPlanResponse & { error?: string };
      if (!resp.ok) {
        throw new Error(data.error || "Song planning failed.");
      }
      setTitle(data.title);
      setLyrics(data.lyrics);
      setBpm(data.bpm);
      setMusicalKey(data.musicalKey);
      setGenre(data.genre);
      setInstrumentPrompt(data.instrumentPrompt);
      setVocalStyle(data.vocalStyle);
      setPlanSource(data.enhancedBy);
    } catch (err) {
      onError?.(err instanceof Error ? err.message : "Song planning failed.");
    } finally {
      setPlanning(false);
    }
  };

  const handleGenerateAceStep = async () => {
    stopPolling();
    setGenerating(true);
    setJobProgress(0.08);
    setJobStage("submitting to ACE-Step 1.5 (bfloat16)");
    setAceStepMeta(null);
    onError?.(null);

    try {
      const effectivePrompt = instrumentPrompt.trim()
        ? `${prompt.trim()} — ${instrumentPrompt.trim()}`
        : prompt.trim();

      const useAsync = true;
      const cleanProfileId =
        voiceProfileId && !voiceProfileId.startsWith("neural:") ? voiceProfileId : undefined;

      const requestPayload: AceStepSongRequest = {
        prompt: effectivePrompt || `${genre} composition`,
        lyrics: variant !== "instrumental" && lyrics.trim() ? lyrics : undefined,
        durationSec: Math.max(1, durationSec),
        anchorKey: musicalKey,
        chordProg: chordProg.map((c) => c.trim()).filter(Boolean),
        songStructure: songStructure.trim() || undefined,
        riffDirections: riffDirections.trim() || undefined,
        includeStems,
        allowRiffs,
        bpm,
        inferenceSteps,
        shift,
        guidanceScale,
        variant,
        quality,
        voiceProfileId: variant === "full_song" ? cleanProfileId : undefined,
        asyncJob: useAsync,
      };

      const resp = await fetch("/api/generate-song", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestPayload),
      });

      const data = (await resp.json()) as Partial<AceStepSongResponse> & {
        job_id?: string;
        status?: string;
        error?: string;
      };
      if (!resp.ok) {
        throw new Error(data.error || "ACE-Step song generation failed.");
      }

      if (data.audio_b64) {
        setResult({
          job_id: `acestep_${Date.now()}`,
          status: "done",
          variant,
          mode,
          audio_b64: data.audio_b64,
          instrumental_b64: data.instrumental_b64,
          karaoke_b64: data.karaoke_b64,
          vocal_b64: data.vocal_b64,
          duration_sec: data.duration_actual ?? durationSec,
          sample_rate: data.sample_rate ?? 48000,
        });
        setAceStepMeta({
          model: data.model,
          dtype: data.dtype,
          chordFragment: data.chord_fragment,
          lrcTimestamps: data.lrc_timestamps,
        });
        setJobProgress(1.0);
        setJobStage("done");
        setGenerating(false);
        return;
      }

      const jobId = data.job_id;
      if (!jobId) {
        throw new Error("No job_id or audio returned from ACE-Step.");
      }

      setJobStage("running ACE-Step 1.5 (SFT + 5Hz LM)");
      let pollFailures = 0;
      pollTimerRef.current = window.setInterval(async () => {
        try {
          const stResp = await fetch(`/api/song-status/${encodeURIComponent(jobId)}`);
          const st = (await stResp.json()) as AceStepJobStatus & { error?: string };
          if (!stResp.ok) {
            throw new Error(st.error || "Failed to check ACE-Step status.");
          }
          pollFailures = 0;
          if (st.status === "running") {
            setJobProgress((p) => Math.min(0.92, p + 0.04));
            setJobStage("synthesizing audio & aligning lyrics/chords...");
          } else if (st.status === "done" && st.result?.audio_b64) {
            stopPolling();
            const r = st.result;
            setResult({
              job_id: jobId,
              status: "done",
              variant,
              mode,
              audio_b64: r.audio_b64,
              instrumental_b64: r.instrumental_b64,
              karaoke_b64: r.karaoke_b64,
              vocal_b64: r.vocal_b64,
              duration_sec: r.duration_actual ?? durationSec,
              sample_rate: r.sample_rate ?? 48000,
            });
            setAceStepMeta({
              model: r.model,
              dtype: r.dtype,
              chordFragment: r.chord_fragment,
              lrcTimestamps: r.lrc_timestamps,
            });
            setJobProgress(1.0);
            setJobStage("done");
            setGenerating(false);
          } else if (st.status === "error") {
            stopPolling();
            setGenerating(false);
            onError?.(st.error || "ACE-Step song generation failed.");
          }
        } catch (pollErr) {
          pollFailures += 1;
          if (pollFailures < 5) {
            setJobStage(`worker busy offloading weights, retrying (${pollFailures}/5)...`);
            return;
          }
          stopPolling();
          setGenerating(false);
          onError?.(pollErr instanceof Error ? pollErr.message : "Song status polling failed.");
        }
      }, 1500);
    } catch (err) {
      stopPolling();
      setGenerating(false);
      onError?.(err instanceof Error ? err.message : "ACE-Step song generation failed.");
    }
  };

  const handleGenerateMusic = async () => {
    if (!prompt.trim() && !lyrics.trim()) {
      onError?.("Please provide a prompt or lyrics before generating music.");
      return;
    }

    if (engine === "acestep") {
      await handleGenerateAceStep();
      return;
    }

    stopPolling();
    setGenerating(true);
    setJobProgress(0.08);
    setJobStage("submitting");
    setAceStepMeta(null);
    onError?.(null);

    try {
      const effectivePrompt = instrumentPrompt.trim()
        ? `${prompt.trim()} — ${instrumentPrompt.trim()}`
        : prompt.trim();

      const resp = await fetch("/api/music-generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode,
          variant,
          prompt: effectivePrompt || `${genre} composition`,
          lyrics: variant === "full_song" ? lyrics : undefined,
          bpm: Math.min(220, Math.max(40, bpm)),
          musicalKey,
          genre,
          voiceProfileId:
            variant === "full_song" ? voiceProfileId || "neural:en-US-AriaNeural" : undefined,
          durationSec: Math.min(30, Math.max(2, durationSec)),
        }),
      });

      const data = (await resp.json()) as MusicGenerateResponse & { error?: string };
      if (!resp.ok) {
        throw new Error(data.error || "Music generation failed.");
      }

      if (data.status === "done" && data.audio_b64) {
        setResult(data);
        setJobProgress(1.0);
        setJobStage("done");
        setGenerating(false);
        return;
      }

      // Async job polling fallback
      const jobId = data.job_id;
      setJobStage(data.status || "queued");
      pollTimerRef.current = window.setInterval(async () => {
        try {
          const stResp = await fetch(`/api/music-status/${encodeURIComponent(jobId)}`);
          const st = (await stResp.json()) as MusicJobStatus;
          if (!stResp.ok) {
            throw new Error(st.error || "Failed to check music status.");
          }
          setJobProgress(st.progress || 0);
          setJobStage(st.stage || st.status);
          if (st.status === "done" && st.audio_b64) {
            stopPolling();
            setResult({
              job_id: st.job_id,
              status: "done",
              variant: st.variant || variant,
              mode,
              audio_b64: st.audio_b64,
              instrumental_b64: st.instrumental_b64,
              vocal_b64: st.vocal_b64,
              duration_sec: Math.min(30, Math.max(2, durationSec)),
              sample_rate: 32000,
            });
            setGenerating(false);
          } else if (st.status === "error") {
            stopPolling();
            setGenerating(false);
            onError?.(st.error || "Music generation failed.");
          }
        } catch (pollErr) {
          stopPolling();
          setGenerating(false);
          onError?.(pollErr instanceof Error ? pollErr.message : "Music status polling failed.");
        }
      }, 1000);
    } catch (err) {
      stopPolling();
      setGenerating(false);
      onError?.(err instanceof Error ? err.message : "Music generation failed.");
    }
  };

  return (
    <div className="p-4 rounded-xl bg-[#110d1b] border border-[#291f42] text-purple-50 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-purple-100 flex items-center gap-2">
            <Music className="w-4 h-4 text-violet-400" />
            AI Music &amp; Song Studio (ACE-Step 1.5 bfloat16 + Legacy)
          </h3>
          <p className="text-[11px] text-purple-300/70">
            Synthesize full songs (1s to unlimited duration), align lyrics &amp; chord progressions, and clone vocals with ACE-Step 1.5 (bfloat16 SFT + CPU offload) or switch to legacy MusicGen.
          </p>
        </div>
        <span className="px-2.5 py-1 rounded-full bg-[#0d0a16] border border-[#2a2042] text-[11px] text-purple-300">
          {profiles.length} cloned voice profile{profiles.length === 1 ? "" : "s"}
        </span>
      </div>

      {/* Engine Selector + Mode & Variant Selectors */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-2">
          <label className="text-[11px] font-medium uppercase tracking-wider text-purple-300/80 block">
            Synthesis Engine
          </label>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => setEngine("acestep")}
              className={`px-2 py-1.5 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                engine === "acestep"
                  ? "bg-emerald-600 text-white"
                  : "bg-[#181228] hover:bg-[#241b3b] text-purple-200 border border-[#342754]"
              }`}
            >
              ACE-Step 1.5 (bfloat16)
            </button>
            <button
              type="button"
              onClick={() => setEngine("legacy")}
              className={`px-2 py-1.5 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                engine === "legacy"
                  ? "bg-amber-600 text-white"
                  : "bg-[#181228] hover:bg-[#241b3b] text-purple-200 border border-[#342754]"
              }`}
            >
              Legacy (MusicGen)
            </button>
          </div>
          {engine === "acestep" && (
            <div className="pt-1">
              <select
                value={quality}
                onChange={(e) => {
                  const nextQ = e.target.value as AceStepQuality;
                  setQuality(nextQ);
                  const opt = QUALITY_OPTIONS.find((q) => q.id === nextQ);
                  if (opt) setInferenceSteps(opt.steps);
                }}
                className="w-full px-2 py-1 rounded bg-[#09070f] border border-[#2f234b] text-[11px] text-purple-100"
              >
                {QUALITY_OPTIONS.map((q) => (
                  <option key={q.id} value={q.id}>
                    {q.label} — {q.hint}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-2">
          <label className="text-[11px] font-medium uppercase tracking-wider text-purple-300/80 block">
            Composition Mode
          </label>
          <div className="grid grid-cols-3 gap-1.5">
            {(
              [
                { id: "auto", label: "Auto (Llama)" },
                { id: "manual", label: "Manual" },
                { id: "hybrid", label: "Hybrid" },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setMode(m.id)}
                className={`px-2 py-1.5 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                  mode === m.id
                    ? "bg-violet-600 text-white"
                    : "bg-[#181228] hover:bg-[#241b3b] text-purple-200 border border-[#342754]"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-2">
          <label className="text-[11px] font-medium uppercase tracking-wider text-purple-300/80 block">
            Output Variant
          </label>
          <div className="grid grid-cols-3 gap-1.5">
            {(
              [
                { id: "karaoke", label: "Karaoke" },
                { id: "full_song", label: "Full Song" },
                { id: "instrumental", label: "Instrumental" },
              ] as const
            ).map((v) => (
              <button
                key={v.id}
                type="button"
                onClick={() => setVariant(v.id)}
                className={`px-2 py-1.5 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                  variant === v.id
                    ? "bg-fuchsia-600 text-white"
                    : "bg-[#181228] hover:bg-[#241b3b] text-purple-200 border border-[#342754]"
                }`}
              >
                {v.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Prompt + Llama 3.2 Song Planner */}
      <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label className="text-xs font-medium text-purple-100">
            Song Concept / Musical Prompt
          </label>
          <div className="flex items-center gap-2">
            {planSource && (
              <span
                className={`px-2 py-0.5 rounded-full text-[10px] border ${
                  planSource === "ollama"
                    ? "bg-emerald-500/15 border-emerald-500/35 text-emerald-300"
                    : "bg-amber-500/15 border-amber-500/35 text-amber-300"
                }`}
              >
                Planned via {planSource === "ollama" ? "Llama 3.2" : "Local Fallback"}
              </span>
            )}
            <button
              type="button"
              onClick={() => void handlePlanSong()}
              disabled={planning || generating}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181228] hover:bg-[#241b3b] border border-fuchsia-500/40 text-xs font-medium text-fuchsia-200 cursor-pointer disabled:opacity-50"
            >
              {planning ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-fuchsia-400" />
              ) : (
                <Sparkles className="w-3.5 h-3.5 text-fuchsia-400" />
              )}
              Plan Song w/ Llama 3.2
            </button>
          </div>
        </div>

        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={2}
          placeholder="Describe mood, instruments, story, and style..."
          className="w-full px-3 py-2 rounded-lg bg-[#09070f] border border-[#2f234b] text-xs text-purple-50 focus:outline-none focus:border-violet-500"
        />

        {(title || instrumentPrompt || vocalStyle) && (
          <div className="p-2.5 rounded-md bg-[#130e20] border border-[#2d2247] text-[11px] text-purple-200/90 space-y-1">
            {title && (
              <div>
                <span className="text-purple-400 font-medium">Title:</span> {title}
              </div>
            )}
            {instrumentPrompt && (
              <div>
                <span className="text-purple-400 font-medium">Arrangement:</span> {instrumentPrompt}
              </div>
            )}
            {vocalStyle && variant === "full_song" && (
              <div>
                <span className="text-purple-400 font-medium">Vocal Direction:</span> {vocalStyle}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Musical Parameters */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-purple-200 flex items-center gap-1">
              <Sliders className="w-3.5 h-3.5 text-violet-400" />
              BPM
            </span>
            <span className="font-mono text-fuchsia-300">{bpm}</span>
          </div>
          <input
            type="range"
            min={40}
            max={240}
            value={bpm}
            onChange={(e) => setBpm(Number(e.target.value))}
            className="w-full accent-violet-500 cursor-pointer"
          />
        </div>

        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-1.5">
          <label className="text-xs text-purple-200 block">Anchor Scale / Key</label>
          <select
            value={musicalKey}
            onChange={(e) => setMusicalKey(e.target.value)}
            className="w-full px-2.5 py-1.5 rounded bg-[#09070f] border border-[#2f234b] text-xs text-purple-100"
          >
            {musicalKey && !MUSICAL_KEYS.includes(musicalKey) && (
              <option value={musicalKey}>{musicalKey}</option>
            )}
            {MUSICAL_KEYS.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </div>

        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-1.5">
          <label className="text-xs text-purple-200 block">Genre</label>
          <select
            value={genre}
            onChange={(e) => setGenre(e.target.value)}
            className="w-full px-2.5 py-1.5 rounded bg-[#09070f] border border-[#2f234b] text-xs text-purple-100"
          >
            {genre && !GENRES.includes(genre) && (
              <option value={genre}>{genre}</option>
            )}
            {GENRES.map((g) => (
              <option key={g} value={g}>
                {g}
              </option>
            ))}
          </select>
        </div>

        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-1.5">
          <div className="flex items-center justify-between text-xs gap-2">
            <span className="text-purple-200">Duration (1s – Unlimited)</span>
            <div className="flex items-center gap-1">
              <input
                type="number"
                min={1}
                step={1}
                value={durationSec}
                onChange={(e) => setDurationSec(Math.max(1, Number(e.target.value) || 1))}
                className="w-16 px-1.5 py-0.5 rounded bg-[#09070f] border border-[#2f234b] text-right font-mono text-xs text-fuchsia-300"
              />
              <span className="text-[11px] text-purple-300/70">s</span>
            </div>
          </div>
          <input
            type="range"
            min={1}
            max={engine === "acestep" ? 600 : 30}
            value={Math.min(engine === "acestep" ? 600 : 30, durationSec)}
            onChange={(e) => setDurationSec(Number(e.target.value))}
            className="w-full accent-fuchsia-500 cursor-pointer"
          />
          <div className="text-[10px] text-purple-300/60">
            {engine === "acestep"
              ? durationSec > 600
                ? `${Math.floor(durationSec / 60)}m ${durationSec % 60}s (auto-stitched chunks)`
                : "Slider up to 600s (10m); type any value above for unlimited"
              : "Legacy MusicGen capped at 30s"}
          </div>
        </div>
      </div>

      {/* Chord Progression & Riff Alignment Builder (ACE-Step) */}
      {engine === "acestep" && (
        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="text-xs font-medium text-purple-100">
                Chord Progression &amp; Harmonic Anchor ({musicalKey})
              </span>
              <p className="text-[10px] text-purple-300/70">
                Keep {musicalKey} as your main scale anchor while customizing individual chords and riffs.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <label className="inline-flex items-center gap-1.5 text-[11px] text-purple-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeStems}
                  onChange={(e) => setIncludeStems(e.target.checked)}
                  className="accent-fuchsia-500"
                />
                Stem Instrumental &amp; Karaoke
              </label>
              <label className="inline-flex items-center gap-1.5 text-[11px] text-purple-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={allowRiffs}
                  onChange={(e) => setAllowRiffs(e.target.checked)}
                  className="accent-violet-500"
                />
                Allow Riffs &amp; Passing Chords
              </label>
              <input
                type="text"
                value={chordMood}
                onChange={(e) => setChordMood(e.target.value)}
                placeholder="Mood hint (e.g. uplifting, tense)"
                className="px-2 py-1 rounded bg-[#09070f] border border-[#2f234b] text-[11px] text-purple-100 w-44"
              />
              <button
                type="button"
                onClick={() => void handleOptimizeChords()}
                disabled={optimizingChords || generating}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#181228] hover:bg-[#241b3b] border border-violet-500/40 text-[11px] font-medium text-violet-200 cursor-pointer disabled:opacity-50"
              >
                {optimizingChords ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Wand2 className="w-3 h-3 text-violet-400" />
                )}
                Optimize Chords w/ Llama 3.2
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {chordProg.map((chord, idx) => (
              <div
                key={idx}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#181228] border border-[#342754]"
              >
                <span className="text-[10px] text-purple-400 font-mono">{idx + 1}.</span>
                <input
                  type="text"
                  value={chord}
                  onChange={(e) => handleUpdateChord(idx, e.target.value)}
                  className="w-14 bg-transparent text-xs font-semibold text-purple-100 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => handleRemoveChord(idx)}
                  className="text-purple-400 hover:text-rose-400 cursor-pointer"
                  title="Remove chord"
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
            ))}
            <div className="inline-flex items-center gap-1">
              <input
                type="text"
                value={newChordInput}
                onChange={(e) => setNewChordInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    handleAddChord();
                  }
                }}
                placeholder="Add (e.g. Fmaj7)"
                className="w-28 px-2 py-1 rounded bg-[#09070f] border border-[#2f234b] text-xs text-purple-100"
              />
              <button
                type="button"
                onClick={handleAddChord}
                className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-xs text-purple-200 cursor-pointer"
              >
                <Plus className="w-3 h-3" />
                Add
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="text-purple-300/80 font-medium">Song Structure:</span>
            <input
              type="text"
              value={songStructure}
              onChange={(e) => setSongStructure(e.target.value)}
              placeholder="[Intro] -> [Verse 1] -> [Chorus] -> [Bridge] -> [Outro]"
              className="flex-1 min-w-[240px] px-2.5 py-1 rounded bg-[#09070f] border border-[#2f234b] text-[11px] text-purple-100"
            />
          </div>

          <div className="space-y-1 text-[11px]">
            <span className="text-purple-300/80 font-medium block">
              Riff &amp; Motif Plan (Synchronized w/ Overall Plot):
            </span>
            <input
              type="text"
              value={riffDirections}
              onChange={(e) => setRiffDirections(e.target.value)}
              placeholder="Auto-populated by Llama 3.2 or enter custom riff/motif cues..."
              className="w-full px-2.5 py-1 rounded bg-[#09070f] border border-[#2f234b] text-[11px] text-purple-100"
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-1 text-[11px]">
            <div className="p-2 rounded bg-[#09070f] border border-[#2f234b] space-y-1">
              <div className="flex justify-between">
                <span className="text-purple-300">Inference Steps</span>
                <span className="font-mono text-fuchsia-300">{inferenceSteps}</span>
              </div>
              <input
                type="range"
                min={4}
                max={60}
                value={inferenceSteps}
                onChange={(e) => setInferenceSteps(Number(e.target.value))}
                className="w-full accent-violet-500 cursor-pointer"
              />
            </div>
            <div className="p-2 rounded bg-[#09070f] border border-[#2f234b] space-y-1">
              <div className="flex justify-between">
                <span className="text-purple-300">Timestep Shift</span>
                <span className="font-mono text-fuchsia-300">{shift.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={1}
                max={5}
                step={0.1}
                value={shift}
                onChange={(e) => setShift(Number(e.target.value))}
                className="w-full accent-violet-500 cursor-pointer"
              />
            </div>
            <div className="p-2 rounded bg-[#09070f] border border-[#2f234b] space-y-1">
              <div className="flex justify-between">
                <span className="text-purple-300">Guidance Scale</span>
                <span className="font-mono text-fuchsia-300">{guidanceScale.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={1}
                max={15}
                step={0.5}
                value={guidanceScale}
                onChange={(e) => setGuidanceScale(Number(e.target.value))}
                className="w-full accent-violet-500 cursor-pointer"
              />
            </div>
          </div>

          {chordAdvice && (
            <div className="p-2.5 rounded-md bg-[#130e20] border border-[#2d2247] text-[11px] text-purple-200/90 space-y-1">
              <div className="flex items-center justify-between">
                <span className="font-medium text-violet-300">
                  Suggested Scale: {chordAdvice.suggestedScale}
                </span>
                <span className="text-[10px] text-purple-400">
                  via {chordAdvice.enhancedBy === "ollama" ? "Llama 3.2" : "Diatonic Fallback"}
                </span>
              </div>
              {chordAdvice.explanation && <div>{chordAdvice.explanation}</div>}
              {chordAdvice.riffIdeas.length > 0 && (
                <div className="text-purple-300/80">
                  <span className="text-purple-400 font-medium">Riff Ideas:</span>{" "}
                  {chordAdvice.riffIdeas.join(" · ")}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Lyrics & Cloned Voice Model (for Full Song) */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        <div className="lg:col-span-2 p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label className="text-xs font-medium text-purple-100">
              Lyrics {variant === "instrumental" && "(Disabled for pure instrumental)"}
            </label>
            <div className="flex flex-wrap items-center gap-1">
              {["[Verse]", "[Chorus]", "[Bridge]", "[Outro]"].map((tag) => (
                <button
                  key={tag}
                  type="button"
                  disabled={variant === "instrumental"}
                  onClick={() => handleInsertLyricTag(tag)}
                  className="px-1.5 py-0.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-[10px] text-purple-200 cursor-pointer disabled:opacity-40"
                >
                  +{tag}
                </button>
              ))}
            </div>
          </div>
          <textarea
            value={lyrics}
            onChange={(e) => setLyrics(e.target.value)}
            disabled={variant === "instrumental"}
            rows={5}
            placeholder="[Verse 1] ..."
            className="w-full px-3 py-2 rounded-lg bg-[#09070f] border border-[#2f234b] text-xs text-purple-50 focus:outline-none focus:border-violet-500 disabled:opacity-45"
          />
        </div>

        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] flex flex-col justify-between gap-3">
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-purple-100 flex items-center gap-1.5">
              <Mic2 className="w-3.5 h-3.5 text-fuchsia-400" />
              Vocal Performer / Reference Voice
            </label>
            <select
              value={voiceProfileId}
              onChange={(e) => {
                userPickedVoiceRef.current = true;
                setVoiceProfileId(e.target.value);
              }}
              disabled={variant !== "full_song"}
              className="w-full px-2.5 py-2 rounded bg-[#09070f] border border-[#2f234b] text-xs text-purple-100 disabled:opacity-45"
            >
              {engine === "acestep" && <option value="">Default ACE-Step Vocalist</option>}
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  Cloned Voice: {p.name}
                </option>
              ))}
              {engine === "legacy" && (
                <>
                  <option value="neural:en-US-AriaNeural">Neural Singer (Aria)</option>
                  <option value="neural:en-US-GuyNeural">Neural Singer (Guy)</option>
                </>
              )}
            </select>
            <p className="text-[10px] text-purple-300/65">
              {engine === "acestep"
                ? variant === "full_song"
                  ? "ACE-Step 1.5 (bfloat16) aligns your full lyrics & chord progression; optional cloned voice guides vocal timbre."
                  : "Selected variant outputs instrumental/karaoke backing aligned to your chord progression."
                : variant === "full_song"
                ? "Legacy MusicGen generates instruments first, unloads VRAM, then XTTS v2 sings."
                : "Selected variant outputs pure instrumental audio with zero vocal stem."}
            </p>
          </div>

          <button
            type="button"
            onClick={() => void handleGenerateMusic()}
            disabled={generating}
            className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 text-xs font-semibold text-white cursor-pointer violet-cta-glow disabled:opacity-50"
          >
            {generating ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Generating ({Math.round(jobProgress * 100)}%)...
              </>
            ) : (
              <>
                <Music className="w-4 h-4" />
                {engine === "acestep" ? "Generate Song (ACE-Step 1.5)" : "Generate Music (Legacy)"}
              </>
            )}
          </button>
        </div>
      </div>

      {/* Progress Bar */}
      {generating && (
        <div className="p-3 rounded-lg bg-[#0d0a16] border border-violet-500/40 space-y-1.5">
          <div className="flex items-center justify-between text-[11px] text-purple-200">
            <span>Stage: {jobStage || "processing"}</span>
            <span>{Math.round(jobProgress * 100)}%</span>
          </div>
          <div className="w-full h-2 rounded-full bg-[#1a132c] overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-violet-500 to-fuchsia-500 transition-all duration-300"
              style={{ width: `${Math.max(5, Math.min(100, Math.round(jobProgress * 100)))}%` }}
            />
          </div>
        </div>
      )}

      {/* Result Playback & Storyboard Integration */}
      {result?.audio_b64 && (
        <div className="p-3.5 rounded-lg bg-[#0d0a16] border border-fuchsia-500/40 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FileAudio className="w-4 h-4 text-fuchsia-400" />
              <span className="text-xs font-semibold text-purple-100">
                Master Track Ready ({result.variant.replace("_", " ")} · {result.mode})
              </span>
              <span className="text-[10px] text-purple-300/70">
                {result.duration_sec.toFixed(1)}s · {result.sample_rate} Hz
                {aceStepMeta?.dtype ? ` · ${aceStepMeta.dtype}` : ""}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <a
                href={result.audio_b64}
                download={`nays_${result.variant}_${result.job_id}.wav`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-xs text-purple-100"
              >
                <Download className="w-3.5 h-3.5 text-violet-300" />
                Download WAV
              </a>
              <button
                type="button"
                onClick={() => onSendAudioToStoryboard(result.audio_b64!)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-fuchsia-600/25 hover:bg-fuchsia-600/40 border border-fuchsia-500/40 text-xs font-medium text-fuchsia-200 cursor-pointer"
              >
                <Film className="w-3.5 h-3.5" />
                Send to Video Storyboard
              </button>
            </div>
          </div>

          <audio key={result.job_id} src={result.audio_b64} controls className="w-full h-9" />

          {aceStepMeta?.chordFragment && (
            <div className="text-[11px] text-purple-300/80 bg-[#120d1f] px-2.5 py-1.5 rounded border border-[#2a2042]">
              <span className="text-purple-400 font-medium">Harmonic Metadata:</span>{" "}
              {aceStepMeta.chordFragment}
            </div>
          )}

          {aceStepMeta?.lrcTimestamps && (
            <div className="text-[11px] text-purple-300/80 bg-[#120d1f] px-2.5 py-1.5 rounded border border-[#2a2042] max-h-28 overflow-y-auto whitespace-pre-wrap font-mono">
              {aceStepMeta.lrcTimestamps}
            </div>
          )}

          {(result.instrumental_b64 || result.karaoke_b64 || result.vocal_b64) && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-1">
              {result.instrumental_b64 && (
                <div className="p-2.5 rounded-md bg-[#120d1f] border border-[#2a2042] space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-medium text-purple-300">Instrumental Stem</span>
                    <a
                      href={result.instrumental_b64}
                      download={`nays_instrumental_${result.job_id}.wav`}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-[10px] text-purple-200"
                    >
                      <Download className="w-3 h-3 text-violet-300" />
                      Download WAV
                    </a>
                  </div>
                  <audio src={result.instrumental_b64} controls className="w-full h-8" />
                </div>
              )}
              {result.karaoke_b64 && (
                <div className="p-2.5 rounded-md bg-[#120d1f] border border-[#2a2042] space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-medium text-fuchsia-300">Karaoke Version (Backing)</span>
                    <a
                      href={result.karaoke_b64}
                      download={`nays_karaoke_${result.job_id}.wav`}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-[10px] text-purple-200"
                    >
                      <Download className="w-3 h-3 text-fuchsia-300" />
                      Download WAV
                    </a>
                  </div>
                  <audio src={result.karaoke_b64} controls className="w-full h-8" />
                </div>
              )}
              {result.vocal_b64 && (
                <div className="p-2.5 rounded-md bg-[#120d1f] border border-[#2a2042] space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-medium text-purple-300">Vocal Stem</span>
                    <a
                      href={result.vocal_b64}
                      download={`nays_vocals_${result.job_id}.wav`}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-[10px] text-purple-200"
                    >
                      <Download className="w-3 h-3 text-violet-300" />
                      Download WAV
                    </a>
                  </div>
                  <audio src={result.vocal_b64} controls className="w-full h-8" />
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
