import React, { useCallback, useEffect, useState } from "react";
import {
  AudioWaveform,
  CheckCircle2,
  Download,
  Loader2,
  Play,
  RefreshCw,
  Volume2,
} from "lucide-react";
import { SfxAudioResponse, SfxId, SfxItem } from "../types";

export interface SoundLibraryPanelProps {
  onError?: (msg: string | null) => void;
}

export const SoundLibraryPanel: React.FC<SoundLibraryPanelProps> = ({ onError }) => {
  const [items, setItems] = useState<SfxItem[]>([]);
  const [loadingList, setLoadingList] = useState<boolean>(false);
  const [loadingSfxId, setLoadingSfxId] = useState<SfxId | null>(null);
  const [activeSfx, setActiveSfx] = useState<SfxAudioResponse | null>(null);
  const [audioCache, setAudioCache] = useState<Partial<Record<SfxId, SfxAudioResponse>>>({});

  const fetchSfxList = useCallback(async () => {
    setLoadingList(true);
    onError?.(null);
    try {
      const resp = await fetch("/api/sfx-list");
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || "Failed to load SFX library.");
      }
      setItems(Array.isArray(data.items) ? data.items : []);
    } catch (err) {
      onError?.(err instanceof Error ? err.message : "Failed to load SFX library.");
    } finally {
      setLoadingList(false);
    }
  }, [onError]);

  useEffect(() => {
    void fetchSfxList();
  }, [fetchSfxList]);

  const handlePlaySfx = async (item: SfxItem) => {
    onError?.(null);
    const cached = audioCache[item.id];
    if (cached) {
      setActiveSfx(cached);
      return;
    }
    setLoadingSfxId(item.id);
    try {
      const resp = await fetch(`/api/sfx/${encodeURIComponent(item.id)}`);
      const data = (await resp.json()) as SfxAudioResponse & { error?: string };
      if (!resp.ok || !data.audio_b64) {
        throw new Error(data.error || `Failed to load SFX '${item.label}'.`);
      }
      setAudioCache((prev) => ({ ...prev, [item.id]: data }));
      setActiveSfx(data);
    } catch (err) {
      onError?.(err instanceof Error ? err.message : "Failed to load SFX audio.");
    } finally {
      setLoadingSfxId(null);
    }
  };

  return (
    <div className="p-4 rounded-xl bg-[#110d1b] border border-[#291f42] text-purple-50 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-purple-100 flex items-center gap-2">
            <AudioWaveform className="w-4 h-4 text-fuchsia-400" />
            Procedural Ambient Sound Library
          </h3>
          <p className="text-[11px] text-purple-300/70">
            Browse, preview, and download the 10 cached procedural WAV soundscapes. You can also layer these per-scene in the Video Storyboard SFX mixer.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void fetchSfxList()}
          disabled={loadingList}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-xs font-medium text-purple-100 cursor-pointer disabled:opacity-50"
        >
          {loadingList ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-fuchsia-400" />
          ) : (
            <RefreshCw className="w-3.5 h-3.5 text-fuchsia-400" />
          )}
          Refresh
        </button>
      </div>

      {activeSfx && (
        <div className="p-3 rounded-lg bg-[#0d0a16] border border-fuchsia-500/35 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-medium text-fuchsia-200">
              <Volume2 className="w-4 h-4 text-fuchsia-400" />
              <span>Now Previewing: {activeSfx.label}</span>
              <span className="text-[10px] text-purple-300/70">
                ({activeSfx.duration_sec.toFixed(1)}s · {activeSfx.sample_rate} Hz)
              </span>
            </div>
            <a
              href={activeSfx.audio_b64}
              download={`${activeSfx.id}.wav`}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-[11px] text-purple-100"
            >
              <Download className="w-3 h-3 text-violet-300" />
              Download WAV
            </a>
          </div>
          <audio key={activeSfx.id} src={activeSfx.audio_b64} controls autoPlay className="w-full h-9" />
        </div>
      )}

      {loadingList && items.length === 0 ? (
        <div className="p-6 rounded-lg bg-[#0d0a16] border border-[#2a2042] flex items-center justify-center gap-2 text-xs text-purple-300/80">
          <Loader2 className="w-4 h-4 animate-spin text-violet-400" />
          Synthesizing &amp; loading cached ambient WAVs...
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
          {items.map((item) => {
            const isActive = activeSfx?.id === item.id;
            const isLoading = loadingSfxId === item.id;
            const cachedAudio = audioCache[item.id];
            return (
              <div
                key={item.id}
                className={`p-3 rounded-lg bg-[#0d0a16] border transition-colors flex items-center justify-between gap-3 ${
                  isActive ? "border-fuchsia-500/60 bg-[#150f24]" : "border-[#2a2042] hover:border-[#3c2d61]"
                }`}
              >
                <div className="min-w-0 space-y-0.5">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-purple-100 truncate">{item.label}</span>
                    {item.cached && (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-[10px] text-emerald-300">
                        <CheckCircle2 className="w-2.5 h-2.5" />
                        Cached
                      </span>
                    )}
                  </div>
                  <div className="text-[11px] text-purple-300/70">
                    {item.filename} · {item.duration_sec.toFixed(1)}s · {Math.round(item.sample_rate / 1000)} kHz
                  </div>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  {cachedAudio && (
                    <a
                      href={cachedAudio.audio_b64}
                      download={`${item.id}.wav`}
                      title={`Download ${item.label} WAV`}
                      className="p-1.5 rounded-md bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-purple-200"
                    >
                      <Download className="w-3.5 h-3.5" />
                    </a>
                  )}
                  <button
                    type="button"
                    onClick={() => void handlePlaySfx(item)}
                    disabled={isLoading}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-gradient-to-r from-violet-600 to-purple-600 hover:from-violet-500 hover:to-purple-500 text-xs font-medium text-white cursor-pointer disabled:opacity-50"
                  >
                    {isLoading ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Play className="w-3.5 h-3.5" />
                    )}
                    {isActive ? "Replay" : "Preview"}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
