import React, { useEffect, useState } from "react";
import {
  Activity,
  AudioWaveform,
  Check,
  Download,
  Film,
  Loader2,
  Music,
  Pencil,
  Plus,
  Sparkles,
  Trash2,
  Volume2,
  Wand2,
} from "lucide-react";
import { CharacterDialogue, VoiceProfile } from "../types";
import { MicRecorder } from "./MicRecorder";
import { MusicStudioPanel } from "./MusicStudioPanel";
import { SoundLibraryPanel } from "./SoundLibraryPanel";
import { VoiceTrainingPanel } from "./VoiceTrainingPanel";

type VoiceStudioTab = "dialogue" | "training" | "sfx" | "music";

interface VoiceStudioProps {
  onSendAudioToStoryboard: (audioDataUrl: string) => void;
}

const NEURAL_VOICES = [
  { id: "neural:en-US-AvaMultilingualNeural", label: "NotebookLM Host: Ava (Natural Warm Female)" },
  { id: "neural:en-US-AndrewMultilingualNeural", label: "NotebookLM Host: Andrew (Natural Warm Male)" },
  { id: "neural:en-US-EmmaMultilingualNeural", label: "NotebookLM Host: Emma (Expressive Female)" },
  { id: "neural:en-US-BrianMultilingualNeural", label: "NotebookLM Host: Brian (Deep Conversational Male)" },
  { id: "neural:en-US-AriaNeural", label: "Studio Neural: Aria (Storyteller Female)" },
  { id: "neural:en-US-GuyNeural", label: "Studio Neural: Guy (Documentary Male)" },
  { id: "neural:en-US-JennyNeural", label: "Studio Neural: Jenny (Friendly Female)" },
  { id: "neural:en-GB-SoniaNeural", label: "Studio Neural: Sonia (British Female)" },
  { id: "neural:en-GB-RyanNeural", label: "Studio Neural: Ryan (British Male)" },
  { id: "neural:en-AU-NatashaNeural", label: "Studio Neural: Natasha (Australian Female)" },
  { id: "neural:en-AU-WilliamMultilingualNeural", label: "Studio Neural: William (Australian Male)" },
  { id: "neural:en-IN-NeerjaExpressiveNeural", label: "Studio Neural: Neerja Expressive (Indian F)" },
  { id: "neural:en-IN-NeerjaNeural", label: "Studio Neural: Neerja (Indian English F)" },
  { id: "neural:en-IN-PrabhatNeural", label: "Studio Neural: Prabhat (Indian English M)" },
];

export const VoiceStudio: React.FC<VoiceStudioProps> = ({ onSendAudioToStoryboard }) => {
  const [profiles, setProfiles] = useState<VoiceProfile[]>([]);
  const [editingProfileId, setEditingProfileId] = useState<string | null>(null);
  const [editingName, setEditingName] = useState("");
  const [isSavingProfile, setIsSavingProfile] = useState(false);

  // NotebookLM 2-Host Podcast Generator state
  const [podcastTopic, setPodcastTopic] = useState("");
  const [hostAVoice, setHostAVoice] = useState("en-US-AvaMultilingualNeural");
  const [hostBVoice, setHostBVoice] = useState("en-US-AndrewMultilingualNeural");
  const [isGeneratingPodcast, setIsGeneratingPodcast] = useState(false);
  const [podcastAudioUrl, setPodcastAudioUrl] = useState<string | null>(null);
  const [podcastTurns, setPodcastTurns] = useState<Array<{ speaker: string; text: string }>>([]);

  const [dialogues, setDialogues] = useState<CharacterDialogue[]>([
    {
      id: "dlg-1",
      characterName: "Narrator",
      profileId: "neural:en-US-AvaMultilingualNeural",
      modulationPrompt: "warm calm storyteller",
      text: "Welcome to Nay's Imaginations. Every frame begins with a single spark of light.",
      pitchShiftSemitones: 0,
      speedFactor: 1.0,
      reverb: 0.0,
      status: "idle",
    },
  ]);

  const [activeSubTab, setActiveSubTab] = useState<VoiceStudioTab>("dialogue");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fetchProfiles = async () => {
    try {
      const res = await fetch("/api/voice-profiles");
      if (res.ok) {
        const data = await res.json();
        const list = (data.profiles || []) as VoiceProfile[];
        setProfiles(list);
        if (list.length > 0) {
          setDialogues((prev) =>
            prev.map((d) => (d.profileId ? d : { ...d, profileId: list[0].id }))
          );
        }
      }
    } catch {
      // ignore offline
    }
  };

  useEffect(() => {
    fetchProfiles();
  }, []);

  const handleSaveVoiceSample = async (wavDataUrl: string, suggestedName: string) => {
    setIsSavingProfile(true);
    setErrorMsg(null);
    try {
      const res = await fetch("/api/voice-profiles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: suggestedName, audioB64: wavDataUrl }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to save voice profile");
      await fetchProfiles();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsSavingProfile(false);
    }
  };

  const handleRenameProfile = async (id: string) => {
    if (!editingName.trim()) return;
    try {
      await fetch(`/api/voice-profiles/${encodeURIComponent(id)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: editingName.trim() }),
      });
      setEditingProfileId(null);
      await fetchProfiles();
    } catch {
      // ignore
    }
  };

  const handleDeleteProfile = async (id: string) => {
    try {
      await fetch(`/api/voice-profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
      await fetchProfiles();
    } catch {
      // ignore
    }
  };

  const handleAutoTuneModulation = async (dlg: CharacterDialogue) => {
    if (!dlg.modulationPrompt.trim()) return;
    setErrorMsg(null);
    try {
      const res = await fetch("/api/suggest-voice-modulation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ description: dlg.modulationPrompt.trim() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Modulation suggestion failed");
      setDialogues((prev) =>
        prev.map((d) =>
          d.id === dlg.id
            ? {
                ...d,
                pitchShiftSemitones: Number(data.pitchShiftSemitones ?? 0),
                speedFactor: Number(data.speedFactor ?? 1.0),
                reverb: Number(data.reverb ?? 0),
                reasoning: data.reasoning,
              }
            : d
        )
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleGenerateSpeech = async (dlg: CharacterDialogue) => {
    if (!dlg.text.trim() || !dlg.profileId) {
      setErrorMsg("Select a cloned voice profile and enter dialogue text first.");
      return;
    }
    setDialogues((prev) =>
      prev.map((d) => (d.id === dlg.id ? { ...d, status: "generating", error: undefined } : d))
    );
    setErrorMsg(null);
    try {
      const isNeural = dlg.profileId.startsWith("neural:");
      const res = await fetch("/api/tts-generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: dlg.text.trim(),
          speakerProfileId: isNeural ? undefined : dlg.profileId,
          genericVoice: isNeural ? dlg.profileId.replace("neural:", "") : undefined,
          pitchShiftSemitones: dlg.pitchShiftSemitones,
          speedFactor: dlg.speedFactor,
          reverb: dlg.reverb,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Voice generation failed");

      setDialogues((prev) =>
        prev.map((d) =>
          d.id === dlg.id ? { ...d, status: "done", audioUrl: data.audio_b64 } : d
        )
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setDialogues((prev) =>
        prev.map((d) => (d.id === dlg.id ? { ...d, status: "error", error: msg } : d))
      );
    }
  };

  const handleGeneratePodcast = async () => {
    if (!podcastTopic.trim()) return;
    setIsGeneratingPodcast(true);
    setErrorMsg(null);
    setPodcastAudioUrl(null);
    try {
      const sRes = await fetch("/api/podcast-script", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: podcastTopic.trim() }),
      });
      const sData = await sRes.json();
      if (!sRes.ok) throw new Error(sData.error || "Failed to generate podcast script");
      const turns = (sData.turns || []) as Array<{ speaker: string; text: string }>;
      setPodcastTurns(turns);

      const aRes = await fetch("/api/podcast-audio", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ turns, hostAVoice, hostBVoice }),
      });
      const aData = await aRes.json();
      if (!aRes.ok) throw new Error(aData.error || "Failed to synthesize podcast audio");
      setPodcastAudioUrl(aData.audio_b64);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsGeneratingPodcast(false);
    }
  };

  return (
    <div className="flex-1 flex min-h-0 bg-[#09070f] text-purple-50">
      {/* Left Voice Profile Library */}
      <aside className="w-96 bg-[#110d1b] border-r border-[#291f42] p-4 overflow-y-auto space-y-4 shrink-0">
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-sm font-semibold text-purple-100">
            <Volume2 className="w-4 h-4 text-fuchsia-400" />
            XTTS v2 Voice Clone Studio
          </div>
          <p className="text-[11px] text-purple-300/70">
            Record or upload a 10–30 second voice sample, then generate character dialogues with Llama 3.2 voice modulation.
          </p>
        </div>

        <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-purple-200">
            Add Voice Sample
          </h3>
          <MicRecorder onAudioReady={handleSaveVoiceSample} />
          {isSavingProfile && (
            <p className="text-[11px] text-violet-300 flex items-center gap-1.5">
              <Loader2 className="w-3 h-3 animate-spin" />
              Saving voice profile...
            </p>
          )}
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-purple-200">
              Cloned Voice Profiles ({profiles.length})
            </h3>
          </div>
          {profiles.length === 0 ? (
            <p className="text-[11px] text-purple-300/60 p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042]">
              No voice profiles saved yet. Record your voice or upload a WAV/MP3 sample above.
            </p>
          ) : (
            <div className="space-y-1.5">
              {profiles.map((p) => (
                <div
                  key={p.id}
                  className="p-2 rounded-lg bg-[#151022] border border-[#2d2247] flex items-center gap-2"
                >
                  <div className="flex-1 min-w-0">
                    {editingProfileId === p.id ? (
                      <div className="flex items-center gap-1">
                        <input
                          type="text"
                          value={editingName}
                          onChange={(e) => setEditingName(e.target.value)}
                          className="w-full rounded bg-[#09070f] border border-violet-400 px-1.5 py-0.5 text-xs text-purple-50"
                          autoFocus
                        />
                        <button
                          type="button"
                          onClick={() => handleRenameProfile(p.id)}
                          className="p-1 rounded bg-violet-600 text-white cursor-pointer"
                        >
                          <Check className="w-3 h-3" />
                        </button>
                      </div>
                    ) : (
                      <>
                        <p className="text-xs font-medium text-purple-100 truncate">{p.name}</p>
                        <p className="text-[10px] text-purple-300/60 font-mono">
                          {(p.size_bytes / 1024).toFixed(0)} KB
                        </p>
                      </>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setEditingProfileId(p.id);
                      setEditingName(p.name);
                    }}
                    className="p-1 rounded hover:bg-[#271e3f] text-purple-300/70 hover:text-purple-100 cursor-pointer"
                  >
                    <Pencil className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteProfile(p.id)}
                    className="p-1 rounded hover:bg-rose-500/20 text-purple-300/70 hover:text-rose-300 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={() =>
            setDialogues((prev) => [
              ...prev,
              {
                id: `dlg-${Date.now()}`,
                characterName: `Character ${prev.length + 1}`,
                profileId: profiles[0]?.id || "",
                modulationPrompt: "",
                text: "",
                pitchShiftSemitones: 0,
                speedFactor: 1.0,
                reverb: 0,
                status: "idle",
              },
            ])
          }
          className="w-full flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-xs font-medium text-purple-100 cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" />
          Add Character Dialogue
        </button>

        {errorMsg && (
          <div className="p-2.5 rounded bg-rose-500/15 border border-rose-500/35 text-[11px] text-rose-200">
            {errorMsg}
          </div>
        )}
      </aside>

      {/* Main Character Dialogues, Voice Training, SFX & AI Music Workspace */}
      <main className="flex-1 p-5 overflow-y-auto space-y-5">
        {/* Sub-Tab Navigation */}
        <div className="inline-flex flex-wrap items-center gap-1 p-1 rounded-lg bg-[#0d0a16] border border-[#2a2042]">
          <button
            type="button"
            onClick={() => setActiveSubTab("dialogue")}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium cursor-pointer transition-colors ${
              activeSubTab === "dialogue"
                ? "bg-violet-600 text-white"
                : "text-purple-200/80 hover:text-purple-50 hover:bg-[#19132b]"
            }`}
          >
            <Volume2 className="w-3.5 h-3.5" />
            Voice & Podcast
          </button>
          <button
            type="button"
            onClick={() => setActiveSubTab("training")}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium cursor-pointer transition-colors ${
              activeSubTab === "training"
                ? "bg-violet-600 text-white"
                : "text-purple-200/80 hover:text-purple-50 hover:bg-[#19132b]"
            }`}
          >
            <Activity className="w-3.5 h-3.5" />
            Voice Training
          </button>
          <button
            type="button"
            onClick={() => setActiveSubTab("sfx")}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium cursor-pointer transition-colors ${
              activeSubTab === "sfx"
                ? "bg-violet-600 text-white"
                : "text-purple-200/80 hover:text-purple-50 hover:bg-[#19132b]"
            }`}
          >
            <AudioWaveform className="w-3.5 h-3.5" />
            Sound Library
          </button>
          <button
            type="button"
            onClick={() => setActiveSubTab("music")}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium cursor-pointer transition-colors ${
              activeSubTab === "music"
                ? "bg-violet-600 text-white"
                : "text-purple-200/80 hover:text-purple-50 hover:bg-[#19132b]"
            }`}
          >
            <Music className="w-3.5 h-3.5" />
            AI Music Studio
          </button>
        </div>

        {activeSubTab === "training" && (
          <VoiceTrainingPanel
            profiles={profiles}
            onProfilesChanged={fetchProfiles}
            onError={setErrorMsg}
          />
        )}

        {activeSubTab === "sfx" && <SoundLibraryPanel onError={setErrorMsg} />}

        {activeSubTab === "music" && (
          <MusicStudioPanel
            profiles={profiles}
            onSendAudioToStoryboard={onSendAudioToStoryboard}
            onError={setErrorMsg}
          />
        )}

        {activeSubTab === "dialogue" && (
          <>
        {/* NotebookLM-Style 2-Host Podcast Overview Card */}
        <div className="p-4 rounded-xl bg-[#110d1b] border border-fuchsia-500/35 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-fuchsia-200 flex items-center gap-1.5">
                <Sparkles className="w-4 h-4 text-fuchsia-400" />
                NotebookLM-Style 2-Host Podcast Overview
              </h3>
              <p className="text-[11px] text-purple-300/70">
                Enter any topic or notes — Llama 3.2 writes a natural 2-host dialogue and neural voices perform it.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
            <div>
              <label className="text-[11px] text-purple-300/75 block mb-0.5">Host A Voice</label>
              <select
                value={hostAVoice}
                onChange={(e) => setHostAVoice(e.target.value)}
                className="w-full rounded bg-[#09070f] border border-[#342754] px-2 py-1.5 text-purple-100"
              >
                {NEURAL_VOICES.map((nv) => (
                  <option key={nv.id} value={nv.id.replace("neural:", "")}>
                    {nv.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="text-[11px] text-purple-300/75 block mb-0.5">Host B Voice</label>
              <select
                value={hostBVoice}
                onChange={(e) => setHostBVoice(e.target.value)}
                className="w-full rounded bg-[#09070f] border border-[#342754] px-2 py-1.5 text-purple-100"
              >
                {NEURAL_VOICES.map((nv) => (
                  <option key={nv.id} value={nv.id.replace("neural:", "")}>
                    {nv.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={podcastTopic}
              onChange={(e) => setPodcastTopic(e.target.value)}
              placeholder="Topic or script notes (e.g. 'Why human creativity thrives alongside AI filmmaking')..."
              className="flex-1 rounded-lg bg-[#09070f] border border-[#2f234b] px-3 py-2 text-xs text-purple-50"
            />
            <button
              type="button"
              onClick={handleGeneratePodcast}
              disabled={!podcastTopic.trim() || isGeneratingPodcast}
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-gradient-to-r from-fuchsia-600 to-violet-600 hover:from-fuchsia-500 hover:to-violet-500 disabled:opacity-45 text-xs font-semibold text-white cursor-pointer shrink-0"
            >
              {isGeneratingPodcast ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Volume2 className="w-3.5 h-3.5" />
              )}
              {isGeneratingPodcast ? "Recording Podcast..." : "Generate Podcast"}
            </button>
          </div>

          {podcastTurns.length > 0 && (
            <div className="p-2.5 rounded-lg bg-[#09070f] border border-[#2a2042] space-y-1 max-h-36 overflow-y-auto text-[11px]">
              {podcastTurns.map((t, idx) => (
                <p key={idx} className="text-purple-100">
                  <strong className={t.speaker === "Host A" ? "text-fuchsia-300" : "text-violet-300"}>
                    {t.speaker}:
                  </strong>{" "}
                  {t.text}
                </p>
              ))}
            </div>
          )}

          {podcastAudioUrl && (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <audio src={podcastAudioUrl} controls className="flex-1 h-9 min-w-[240px]" />
              <button
                type="button"
                onClick={() => onSendAudioToStoryboard(podcastAudioUrl)}
                className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-fuchsia-600/25 hover:bg-fuchsia-600/40 border border-fuchsia-500/40 text-[11px] font-medium text-fuchsia-200 cursor-pointer"
              >
                <Film className="w-3.5 h-3.5" />
                Send to Video Storyboard
              </button>
              <a
                href={podcastAudioUrl}
                download="nays-imaginations-podcast.wav"
                className="p-1.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-purple-200"
                title="Download Podcast WAV"
              >
                <Download className="w-3.5 h-3.5" />
              </a>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {dialogues.map((dlg) => (
            <div
              key={dlg.id}
              className="p-4 rounded-xl bg-[#110d1b] border border-[#291f42] space-y-3"
            >
              <div className="flex items-center justify-between gap-2">
                <input
                  type="text"
                  value={dlg.characterName}
                  onChange={(e) =>
                    setDialogues((prev) =>
                      prev.map((d) =>
                        d.id === dlg.id ? { ...d, characterName: e.target.value } : d
                      )
                    )
                  }
                  className="bg-transparent text-sm font-semibold text-purple-100 focus:outline-none border-b border-transparent focus:border-violet-400"
                />
                <select
                  value={dlg.profileId}
                  onChange={(e) =>
                    setDialogues((prev) =>
                      prev.map((d) =>
                        d.id === dlg.id ? { ...d, profileId: e.target.value } : d
                      )
                    )
                  }
                  className="rounded bg-[#09070f] border border-[#342754] px-2 py-1 text-xs text-purple-100"
                >
                  <optgroup label="Studio Neural Voices (NotebookLM-Style)">
                    {NEURAL_VOICES.map((nv) => (
                      <option key={nv.id} value={nv.id}>
                        {nv.label}
                      </option>
                    ))}
                  </optgroup>
                  {profiles.length > 0 && (
                    <optgroup label="Your Cloned Voice Profiles">
                      {profiles.map((p) => (
                        <option key={p.id} value={p.id}>
                          Cloned: {p.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              </div>

              {/* Llama 3.2 Voice Modulation Prompt */}
              <div className="flex gap-2">
                <input
                  type="text"
                  value={dlg.modulationPrompt}
                  onChange={(e) =>
                    setDialogues((prev) =>
                      prev.map((d) =>
                        d.id === dlg.id ? { ...d, modulationPrompt: e.target.value } : d
                      )
                    )
                  }
                  placeholder="Modulation prompt (e.g. 'feminine young', 'aged wise elder in cavern')..."
                  className="flex-1 rounded-lg bg-[#09070f] border border-[#2f234b] px-2.5 py-1.5 text-xs text-purple-50"
                />
                <button
                  type="button"
                  onClick={() => handleAutoTuneModulation(dlg)}
                  disabled={!dlg.modulationPrompt.trim()}
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#1a132b] hover:bg-[#261c3f] border border-violet-500/40 text-xs text-violet-200 cursor-pointer"
                >
                  <Wand2 className="w-3.5 h-3.5 text-violet-400" />
                  Auto-Tune
                </button>
              </div>

              {dlg.reasoning && (
                <p className="text-[11px] text-violet-300/85 bg-violet-500/10 p-2 rounded border border-violet-500/25">
                  {dlg.reasoning}
                </p>
              )}

              {/* Modulation Sliders */}
              <div className="grid grid-cols-3 gap-3 text-[11px]">
                <div>
                  <div className="flex justify-between text-purple-200">
                    <span>Pitch</span>
                    <span className="font-mono">{dlg.pitchShiftSemitones.toFixed(1)} st</span>
                  </div>
                  <input
                    type="range"
                    min={-12}
                    max={12}
                    step={0.5}
                    value={dlg.pitchShiftSemitones}
                    onChange={(e) =>
                      setDialogues((prev) =>
                        prev.map((d) =>
                          d.id === dlg.id
                            ? { ...d, pitchShiftSemitones: Number(e.target.value) }
                            : d
                        )
                      )
                    }
                    className="w-full accent-violet-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-purple-200">
                    <span>Speed</span>
                    <span className="font-mono">{dlg.speedFactor.toFixed(2)}x</span>
                  </div>
                  <input
                    type="range"
                    min={0.6}
                    max={1.5}
                    step={0.05}
                    value={dlg.speedFactor}
                    onChange={(e) =>
                      setDialogues((prev) =>
                        prev.map((d) =>
                          d.id === dlg.id
                            ? { ...d, speedFactor: Number(e.target.value) }
                            : d
                        )
                      )
                    }
                    className="w-full accent-violet-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-purple-200">
                    <span>Reverb</span>
                    <span className="font-mono">{Math.round(dlg.reverb * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.9}
                    step={0.05}
                    value={dlg.reverb}
                    onChange={(e) =>
                      setDialogues((prev) =>
                        prev.map((d) =>
                          d.id === dlg.id ? { ...d, reverb: Number(e.target.value) } : d
                        )
                      )
                    }
                    className="w-full accent-violet-500"
                  />
                </div>
              </div>

              <textarea
                rows={3}
                value={dlg.text}
                onChange={(e) =>
                  setDialogues((prev) =>
                    prev.map((d) => (d.id === dlg.id ? { ...d, text: e.target.value } : d))
                  )
                }
                placeholder="Enter character dialogue line..."
                className="w-full rounded-lg bg-[#09070f] border border-[#2f234b] focus:border-violet-400 focus:outline-none p-2 text-xs text-purple-50 resize-none"
              />

              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => handleGenerateSpeech(dlg)}
                  disabled={dlg.status === "generating" || !dlg.profileId || !dlg.text.trim()}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-violet-600 to-purple-600 hover:from-violet-500 hover:to-purple-500 disabled:opacity-45 text-xs font-semibold text-white violet-cta-glow cursor-pointer"
                >
                  {dlg.status === "generating" ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="w-3.5 h-3.5" />
                  )}
                  {dlg.status === "generating" ? "Synthesizing..." : "Generate Voiceover"}
                </button>

                {dlg.audioUrl && (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onSendAudioToStoryboard(dlg.audioUrl!)}
                      className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-fuchsia-600/25 hover:bg-fuchsia-600/40 border border-fuchsia-500/40 text-[11px] font-medium text-fuchsia-200 cursor-pointer"
                    >
                      <Film className="w-3.5 h-3.5" />
                      Send to Video Storyboard
                    </button>
                    <a
                      href={dlg.audioUrl}
                      download={`${dlg.characterName.replace(/\s+/g, "_")}.wav`}
                      className="p-1.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-purple-200"
                      title="Download WAV"
                    >
                      <Download className="w-3.5 h-3.5" />
                    </a>
                  </div>
                )}
              </div>

              {dlg.error && (
                <p className="text-[11px] text-rose-300 bg-rose-500/10 p-2 rounded border border-rose-500/30">
                  {dlg.error}
                </p>
              )}

              {dlg.audioUrl && (
                <audio src={dlg.audioUrl} controls className="w-full h-9 pt-1" />
              )}
            </div>
          ))}
        </div>
          </>
        )}
      </main>
    </div>
  );
};
