import React, { useEffect, useRef, useState } from "react";
import { FolderOpen, Mic, Square, Upload } from "lucide-react";

export interface MicRecorderProps {
  onAudioReady: (wavDataUrl: string, suggestedName: string) => void;
  /** Called with ALL files when multiple are dropped/picked at once */
  onMultipleAudioReady?: (files: Array<{ wavDataUrl: string; suggestedName: string }>) => void;
  recordLabel?: string;
  uploadLabel?: string;
  disabled?: boolean;
  compact?: boolean;
  /** Allow multi-file / folder selection (default true) */
  allowMultiple?: boolean;
}

/** Supported audio MIME types accepted by the browser WebAudio API (decode path). */
const AUDIO_ACCEPT =
  "audio/*,.wav,.mp3,.m4a,.aac,.ogg,.oga,.flac,.opus,.weba,.webm,.aif,.aiff,.caf";

function encodeWavFromFloat32(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

/** Decode ANY browser-decodable audio file to mono WAV data URL. No size limit enforced. */
async function blobToWavDataUrl(blob: Blob): Promise<string> {
  const arrayBuffer = await blob.arrayBuffer();
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    // Mix down to mono
    let mono: Float32Array;
    if (decoded.numberOfChannels === 1) {
      mono = decoded.getChannelData(0);
    } else {
      mono = new Float32Array(decoded.length);
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        const ch_data = decoded.getChannelData(ch);
        for (let i = 0; i < decoded.length; i++) mono[i] += ch_data[i];
      }
      for (let i = 0; i < mono.length; i++) mono[i] /= decoded.numberOfChannels;
    }
    const wavBlob = encodeWavFromFloat32(mono, decoded.sampleRate);
    return await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Failed to encode WAV"));
      reader.readAsDataURL(wavBlob);
    });
  } finally {
    await ctx.close();
  }
}

function baseName(filename: string): string {
  return filename.replace(/\.[^.]+$/, "");
}

async function processFile(file: File): Promise<{ wavDataUrl: string; suggestedName: string }> {
  try {
    const wavUrl = await blobToWavDataUrl(file);
    return { wavDataUrl: wavUrl, suggestedName: baseName(file.name) };
  } catch {
    // Fallback: pass raw data URL — backend will handle format conversion via librosa
    const rawUrl = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Failed to read file"));
      reader.readAsDataURL(file);
    });
    return { wavDataUrl: rawUrl, suggestedName: baseName(file.name) };
  }
}

export const MicRecorder: React.FC<MicRecorderProps> = ({
  onAudioReady,
  onMultipleAudioReady,
  recordLabel = "Record Mic (10–30s)",
  uploadLabel = "Upload Audio",
  disabled = false,
  compact = false,
  allowMultiple = true,
}) => {
  const [isRecording, setIsRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [processingCount, setProcessingCount] = useState(0);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      const mr = mediaRecorderRef.current;
      if (mr && mr.state !== "inactive") {
        try { mr.stop(); } catch { /* ignore */ }
      }
      mediaRecorderRef.current = null;
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((tr) => tr.stop());
        streamRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!isRecording) return;
    const t = setInterval(() => setElapsedSec((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, [isRecording]);

  const startRecording = async () => {
    if (disabled) return;
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!isMountedRef.current) { stream.getTracks().forEach((tr) => tr.stop()); return; }
      streamRef.current = stream;
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data); };
      mr.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        if (streamRef.current === stream) streamRef.current = null;
        if (!isMountedRef.current) return;
        const blob = new Blob(chunksRef.current, { type: mr.mimeType || "audio/webm" });
        try {
          const wavUrl = await blobToWavDataUrl(blob);
          if (isMountedRef.current) onAudioReady(wavUrl, `Mic Recording ${new Date().toLocaleTimeString()}`);
        } catch (err) {
          if (isMountedRef.current) setError(err instanceof Error ? err.message : "Failed to process recording");
        }
      };
      mediaRecorderRef.current = mr;
      mr.start();
      setElapsedSec(0);
      setIsRecording(true);
    } catch (err) {
      if (isMountedRef.current) setError(err instanceof Error ? err.message : "Microphone access denied");
    }
  };

  const stopRecording = () => {
    const mr = mediaRecorderRef.current;
    if (mr && mr.state !== "inactive") mr.stop();
    setIsRecording(false);
  };

  /** Process one or many files and dispatch appropriately */
  const handleFiles = async (files: File[]) => {
    if (disabled || files.length === 0) return;
    setError(null);

    // Filter to audio files
    const audioFiles = files.filter((f) => f.type.startsWith("audio/") || /\.(wav|mp3|m4a|aac|ogg|oga|flac|opus|aif|aiff|weba|webm|caf)$/i.test(f.name));
    if (audioFiles.length === 0) { setError("No audio files found in selection."); return; }

    if (audioFiles.length === 1) {
      setProcessingCount(1);
      try {
        const result = await processFile(audioFiles[0]);
        if (isMountedRef.current) onAudioReady(result.wavDataUrl, result.suggestedName);
      } catch (err) {
        if (isMountedRef.current) setError(err instanceof Error ? err.message : "Failed to process file");
      } finally {
        if (isMountedRef.current) setProcessingCount(0);
      }
      return;
    }

    // Multiple files
    setProcessingCount(audioFiles.length);
    try {
      const results = await Promise.all(audioFiles.map(processFile));
      if (!isMountedRef.current) return;
      if (onMultipleAudioReady) {
        onMultipleAudioReady(results);
      } else {
        // Fallback: dispatch one at a time via onAudioReady
        for (const r of results) onAudioReady(r.wavDataUrl, r.suggestedName);
      }
    } catch (err) {
      if (isMountedRef.current) setError(err instanceof Error ? err.message : "Failed to process files");
    } finally {
      if (isMountedRef.current) setProcessingCount(0);
    }
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files ?? []);
    e.target.value = "";
    void handleFiles(files);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (disabled) return;
    const files = Array.from(e.dataTransfer.files);
    void handleFiles(files);
  };

  const handleDragOver = (e: React.DragEvent) => { e.preventDefault(); if (!disabled) setIsDragOver(true); };
  const handleDragLeave = () => setIsDragOver(false);

  const btnPadding = compact ? "py-1.5 px-2.5" : "py-2 px-3";
  const isProcessing = processingCount > 0;

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2 flex-wrap">
        {!isRecording ? (
          <button
            type="button"
            disabled={disabled || isProcessing}
            onClick={startRecording}
            className={`flex-1 flex items-center justify-center gap-1.5 ${btnPadding} rounded-lg bg-gradient-to-r from-violet-600 to-purple-600 hover:from-violet-500 hover:to-purple-500 disabled:opacity-45 disabled:cursor-not-allowed text-xs font-semibold text-white violet-cta-glow cursor-pointer`}
          >
            <Mic className="w-3.5 h-3.5" />
            {recordLabel}
          </button>
        ) : (
          <button
            type="button"
            onClick={stopRecording}
            className={`flex-1 flex items-center justify-center gap-1.5 ${btnPadding} rounded-lg bg-rose-600 hover:bg-rose-500 text-xs font-semibold text-white animate-pulse cursor-pointer`}
          >
            <Square className="w-3.5 h-3.5" />
            Stop Recording ({elapsedSec}s)
          </button>
        )}

        {/* Single-file / multi-file upload */}
        <input
          ref={fileInputRef}
          type="file"
          accept={AUDIO_ACCEPT}
          multiple={allowMultiple}
          disabled={disabled}
          className="hidden"
          onChange={handleInputChange}
        />
        <button
          type="button"
          disabled={disabled || isRecording || isProcessing}
          onClick={() => fileInputRef.current?.click()}
          title="Upload one or more audio files (WAV, MP3, M4A, FLAC, OGG, AAC, OPUS…)"
          className={`flex items-center gap-1.5 ${btnPadding} rounded-lg bg-[#1a132b] hover:bg-[#261c3f] disabled:opacity-45 disabled:cursor-not-allowed border border-[#3a2c5b] text-xs font-medium text-purple-200 cursor-pointer`}
        >
          <Upload className="w-3.5 h-3.5 text-violet-400" />
          {uploadLabel}
        </button>

        {/* Folder picker */}
        {allowMultiple && (
          <>
            <input
              ref={folderInputRef}
              type="file"
              accept={AUDIO_ACCEPT}
              multiple
              webkitdirectory=""
              disabled={disabled}
              className="hidden"
              onChange={handleInputChange}
            />
            <button
              type="button"
              disabled={disabled || isRecording || isProcessing}
              onClick={() => folderInputRef.current?.click()}
              title="Pick an entire folder of audio files"
              className={`flex items-center gap-1.5 ${btnPadding} rounded-lg bg-[#1a132b] hover:bg-[#261c3f] disabled:opacity-45 disabled:cursor-not-allowed border border-[#3a2c5b] text-xs font-medium text-purple-200 cursor-pointer`}
            >
              <FolderOpen className="w-3.5 h-3.5 text-violet-400" />
              Folder
            </button>
          </>
        )}
      </div>

      {/* Drag-and-drop zone */}
      {allowMultiple && !isRecording && (
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          className={`relative flex flex-col items-center justify-center gap-1 rounded-lg border-2 border-dashed transition-colors py-3 px-4 cursor-default select-none
            ${isDragOver ? "border-violet-400 bg-violet-900/20" : "border-[#3a2c5b] bg-[#13102000]"}
            ${disabled ? "opacity-40 pointer-events-none" : ""}`}
        >
          <Upload className={`w-4 h-4 ${isDragOver ? "text-violet-300" : "text-purple-500"}`} />
          <span className="text-[11px] text-purple-400 text-center leading-tight">
            {isProcessing
              ? `Processing ${processingCount} file${processingCount > 1 ? "s" : ""}…`
              : "Drop audio files or folders here\nWAV · MP3 · M4A · FLAC · OGG · AAC · OPUS · any audio"}
          </span>
        </div>
      )}

      {error && <p className="text-[11px] text-rose-300">{error}</p>}
    </div>
  );
};
