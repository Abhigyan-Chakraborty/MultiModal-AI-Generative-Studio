import React from "react";
import {
  Copy,
  Download,
  Film,
  Image as ImageIcon,
  Maximize,
  Mic,
  Minimize,
  Redo2,
  SplitSquareHorizontal,
  Undo2,
  Upload,
  ZoomIn,
  ZoomOut,
  Maximize2,
} from "lucide-react";
import { AppTab, HealthResponse, WorkspaceMode } from "../types";

interface TopBarProps {
  appTab: AppTab;
  onChangeAppTab: (tab: AppTab) => void;
  workspaceMode: WorkspaceMode;
  hasCopiedStamp: boolean;
  imageName: string;
  imageSize: { width: number; height: number } | null;
  zoom: number;
  compareMode: boolean;
  canUndoMask: boolean;
  canRedoMask: boolean;
  health: HealthResponse | null;
  onOpenBrandScreen: () => void;
  onChangeWorkspaceMode: (mode: WorkspaceMode) => void;
  onUploadFile: (file: File) => void;
  onLoadSample: (variant: "studio" | "courtyard") => void;
  onZoomChange: (nextZoom: number) => void;
  onFitScreen: () => void;
  onToggleCompare: () => void;
  onUndoMask: () => void;
  onRedoMask: () => void;
  onExport: (format: "png" | "jpeg" | "webp") => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  appTab,
  onChangeAppTab,
  workspaceMode,
  hasCopiedStamp,
  imageName,
  imageSize,
  zoom,
  compareMode,
  canUndoMask,
  canRedoMask,
  health,
  onOpenBrandScreen,
  onChangeWorkspaceMode,
  onUploadFile,
  onLoadSample,
  onZoomChange,
  onFitScreen,
  onToggleCompare,
  onUndoMask,
  onRedoMask,
  onExport,
}) => {
  const fileInputRef = React.useRef<HTMLInputElement>(null);
  const [isFullscreen, setIsFullscreen] = React.useState(false);

  React.useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  const toggleFullscreen = async () => {
    try {
      if (!document.fullscreenElement) {
        await document.documentElement.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // ignore if browser blocks
    }
  };

  const ollamaOk = Boolean(health?.ollama?.reachable && health?.ollama?.modelAvailable);
  const ollamaReachable = Boolean(health?.ollama?.reachable);
  const workerOk = Boolean(health?.aiWorker?.reachable);
  const gpuLabel = health?.aiWorker?.cuda_available
    ? health.aiWorker.gpu_name?.replace("NVIDIA GeForce ", "") || "CUDA GPU"
    : health?.aiWorker?.mode === "mock"
      ? "Mock Engine"
      : "CPU / Offline";

  return (
    <header className="min-h-12 bg-[#110d1b] border-b border-[#291f42] violet-panel-glow px-3 py-1 flex flex-wrap items-center justify-between gap-2 shrink-0">
      {/* Brand + File controls */}
      <div className="flex items-center gap-2.5 min-w-0">
        <button
          type="button"
          onClick={onOpenBrandScreen}
          title="View Nay's Imaginations Logo Screen"
          className="flex items-center gap-2 pr-2.5 border-r border-[#2b2044] hover:opacity-95 transition cursor-pointer"
        >
          <div className="h-8 px-1.5 rounded-md bg-[#181228] border border-purple-500/30 shadow-[0_0_14px_rgba(168,85,247,0.3)] flex items-center justify-center">
            <img
              src="/nays-logo.png"
              alt="Nay's Imaginations"
              className="h-5 w-auto object-contain logo-glow"
            />
          </div>
          <span className="font-semibold text-sm tracking-wide text-purple-50 whitespace-nowrap">
            Nay&apos;s Imaginations
          </span>
        </button>

        {/* Studio Mode Tabs: Photo | Video | Voice */}
        <div className="flex items-center bg-[#0b0813] p-0.5 rounded-lg border border-[#2a2042]">
          <button
            type="button"
            onClick={() => onChangeAppTab("photo")}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
              appTab === "photo"
                ? "bg-violet-600 text-white shadow-[0_0_10px_rgba(139,92,246,0.4)]"
                : "text-purple-300/70 hover:text-purple-100"
            }`}
          >
            <ImageIcon className="w-3.5 h-3.5" />
            Photo
          </button>
          <button
            type="button"
            onClick={() => onChangeAppTab("video")}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
              appTab === "video"
                ? "bg-violet-600 text-white shadow-[0_0_10px_rgba(139,92,246,0.4)]"
                : "text-purple-300/70 hover:text-purple-100"
            }`}
          >
            <Film className="w-3.5 h-3.5" />
            Video
          </button>
          <button
            type="button"
            onClick={() => onChangeAppTab("voice")}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
              appTab === "voice"
                ? "bg-fuchsia-600 text-white shadow-[0_0_10px_rgba(217,70,239,0.4)]"
                : "text-purple-300/70 hover:text-purple-100"
            }`}
          >
            <Mic className="w-3.5 h-3.5" />
            Voice
          </button>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*,.heic,.heif,.avif,.tif,.tiff,.bmp,.webp"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onUploadFile(f);
            e.target.value = "";
          }}
        />

        <div className="flex items-center bg-[#0b0813] p-0.5 rounded-lg border border-[#2a2042]">
          <button
            onClick={() => onChangeWorkspaceMode("target")}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
              workspaceMode === "target"
                ? "bg-gradient-to-r from-violet-600 to-purple-600 text-white shadow-[0_0_12px_rgba(139,92,246,0.4)]"
                : "text-purple-300/70 hover:text-purple-100"
            }`}
          >
            <ImageIcon className="w-3.5 h-3.5" />
            Target
          </button>
          <button
            onClick={() => onChangeWorkspaceMode("source")}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
              workspaceMode === "source"
                ? "bg-fuchsia-500 text-slate-950 font-semibold shadow-[0_0_12px_rgba(217,70,239,0.45)]"
                : "text-purple-300/70 hover:text-purple-100"
            }`}
          >
            <Copy className="w-3.5 h-3.5" />
            Copy Source
            {hasCopiedStamp && workspaceMode !== "source" && (
              <span className="w-1.5 h-1.5 rounded-full bg-fuchsia-400" />
            )}
          </button>
        </div>

        <button
          onClick={() => fileInputRef.current?.click()}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded bg-[#1a142a] hover:bg-[#241b3a] text-xs font-medium text-purple-100 border border-[#342754] transition cursor-pointer"
        >
          <Upload className="w-3.5 h-3.5 text-purple-300" />
          {workspaceMode === "source" ? "Open Source" : "Open Target"}
        </button>

        <div className="hidden xl:flex items-center gap-1">
          <button
            onClick={() => onLoadSample("studio")}
            className="px-2 py-1 rounded text-[11px] bg-[#161024] hover:bg-[#221938] text-purple-200/80 border border-[#2d2247] cursor-pointer"
          >
            Sample: Studio
          </button>
          <button
            onClick={() => onLoadSample("courtyard")}
            className="px-2 py-1 rounded text-[11px] bg-[#161024] hover:bg-[#221938] text-purple-200/80 border border-[#2d2247] cursor-pointer"
          >
            Sample: Courtyard
          </button>
        </div>

        {imageSize && (
          <span className="hidden md:inline text-xs text-purple-300/65 truncate max-w-[200px]">
            {imageName} ({imageSize.width}×{imageSize.height})
          </span>
        )}
      </div>

      {/* Center Canvas Controls */}
      <div className="flex items-center gap-1.5">
        <button
          onClick={onUndoMask}
          disabled={!canUndoMask}
          title="Undo Mask Stroke (Ctrl+Z)"
          className="p-1.5 rounded bg-[#161024] hover:bg-[#241b3a] disabled:opacity-35 text-purple-100 cursor-pointer disabled:cursor-not-allowed"
        >
          <Undo2 className="w-4 h-4" />
        </button>
        <button
          onClick={onRedoMask}
          disabled={!canRedoMask}
          title="Redo Mask Stroke (Ctrl+Y)"
          className="p-1.5 rounded bg-[#161024] hover:bg-[#241b3a] disabled:opacity-35 text-purple-100 cursor-pointer disabled:cursor-not-allowed"
        >
          <Redo2 className="w-4 h-4" />
        </button>

        <div className="h-4 w-px bg-[#2d2247] mx-1" />

        <button
          onClick={() => onZoomChange(Math.max(0.15, zoom - 0.15))}
          title="Zoom Out"
          className="p-1.5 rounded bg-[#161024] hover:bg-[#241b3a] text-purple-100 cursor-pointer"
        >
          <ZoomOut className="w-4 h-4" />
        </button>
        <span className="text-xs font-mono text-purple-200 w-12 text-center">
          {Math.round(zoom * 100)}%
        </span>
        <button
          onClick={() => onZoomChange(Math.min(4, zoom + 0.15))}
          title="Zoom In"
          className="p-1.5 rounded bg-[#161024] hover:bg-[#241b3a] text-purple-100 cursor-pointer"
        >
          <ZoomIn className="w-4 h-4" />
        </button>
        <button
          onClick={onFitScreen}
          title="Fit to Screen"
          className="p-1.5 rounded bg-[#161024] hover:bg-[#241b3a] text-purple-100 cursor-pointer"
        >
          <Maximize2 className="w-3.5 h-3.5" />
        </button>

        <div className="h-4 w-px bg-[#2d2247] mx-1" />

        <button
          onClick={onToggleCompare}
          title="Toggle Before / After Split Wipe"
          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded text-xs font-medium border transition cursor-pointer ${
            compareMode
              ? "bg-violet-600/25 border-violet-400 text-violet-200 shadow-[0_0_10px_rgba(139,92,246,0.3)]"
              : "bg-[#161024] border-[#2d2247] text-purple-200/80 hover:bg-[#221938]"
          }`}
        >
          <SplitSquareHorizontal className="w-3.5 h-3.5" />
          Compare
        </button>
      </div>

      {/* Right Status Pills & Export */}
      <div className="flex items-center gap-2">
        <div
          title={
            ollamaOk
              ? `Ollama connected (${health?.ollama.model})`
              : ollamaReachable
                ? `Ollama online, pull model: ollama pull ${health?.ollama.model}`
                : `Ollama offline (${health?.ollama.error || "not running"})`
          }
          className={`hidden lg:flex items-center gap-1.5 px-2 py-1 rounded-full text-[11px] border ${
            ollamaOk
              ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
              : ollamaReachable
                ? "bg-amber-500/10 border-amber-500/30 text-amber-300"
                : "bg-rose-500/10 border-rose-500/30 text-rose-300"
          }`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              ollamaOk ? "bg-emerald-400" : ollamaReachable ? "bg-amber-400" : "bg-rose-400"
            }`}
          />
          Ollama 3.2
        </div>

        <div
          title={
            workerOk
              ? `Diffusers Worker ready (${gpuLabel})`
              : `Diffusers Worker offline (${health?.aiWorker?.error || "start ai-worker"})`
          }
          className={`hidden lg:flex items-center gap-1.5 px-2 py-1 rounded-full text-[11px] border ${
            workerOk
              ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
              : "bg-rose-500/10 border-rose-500/30 text-rose-300"
          }`}
        >
          <span className={`w-1.5 h-1.5 rounded-full ${workerOk ? "bg-emerald-400" : "bg-rose-400"}`} />
          {workerOk ? gpuLabel : "GPU Offline"}
        </div>

        <div className="relative group flex items-center gap-1.5">
          <button
            onClick={() => onExport("png")}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-gradient-to-r from-violet-600 to-purple-600 hover:from-violet-500 hover:to-purple-500 text-xs font-medium text-white violet-cta-glow border border-purple-400/25 transition cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export PNG
          </button>
          <button
            type="button"
            onClick={toggleFullscreen}
            title={isFullscreen ? "Exit Fullscreen (Esc / F11)" : "Enter True Fullscreen (F11)"}
            className="p-1.5 rounded bg-[#161024] hover:bg-[#241b3a] border border-[#342754] text-purple-200 cursor-pointer"
          >
            {isFullscreen ? <Minimize className="w-4 h-4" /> : <Maximize className="w-4 h-4" />}
          </button>
        </div>
      </div>
    </header>
  );
};
