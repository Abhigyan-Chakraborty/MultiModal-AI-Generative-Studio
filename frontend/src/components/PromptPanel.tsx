import React from "react";
import {
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Eraser,
  Layers,
  Loader2,
  Pencil,
  Sparkles,
  StopCircle,
  Trash2,
  UserCheck,
  Wand2,
} from "lucide-react";
import {
  AutoPresetId,
  CopiedStamp,
  EnhancedPromptResult,
  ParameterMode,
  StampPlacement,
  ToolType,
  WorkspaceMode,
} from "../types";

export interface GanBlendRefineBadgeInfo {
  facesDetected: number;
  gfpganApplied: boolean;
  lamaApplied: boolean;
  elapsedMs: number;
  presetLabel?: string;
  reasoning?: string;
  enhancedBy?: "ollama" | "fallback";
}

interface PromptPanelProps {
  workspaceMode: WorkspaceMode;
  activeTool: ToolType;
  imageSize: { width: number; height: number } | null;
  brushSize: number;
  brushHardness: number;
  featherPx: number;
  paddingRatio: number;
  rawPrompt: string;
  negativePrompt: string;
  autoEnhance: boolean;
  parameterMode: ParameterMode;
  wholeImageMode: boolean;
  strength: number;
  guidanceScale: number;
  steps: number;
  seed: number;
  modelId: string;
  maskCoveragePct: number;
  isEnhancing: boolean;
  isGenerating: boolean;
  enhancedPreview: EnhancedPromptResult | null;
  errorMsg: string | null;
  stamps: CopiedStamp[];
  activeStamp: CopiedStamp | null;
  stampPlacement: StampPlacement | null;
  clipToTargetMask: boolean;
  colorMatchStrength: number;
  ganBlendAssist: boolean;
  ganAssistStatus?: string | null;
  lastGanRefineInfo?: GanBlendRefineBadgeInfo | null;
  onChangeBrushSize: (v: number) => void;
  onChangeBrushHardness: (v: number) => void;
  onChangeFeatherPx: (v: number) => void;
  onChangePaddingRatio: (v: number) => void;
  onChangeRawPrompt: (v: string) => void;
  onChangeNegativePrompt: (v: string) => void;
  onToggleAutoEnhance: (v: boolean) => void;
  onChangeParameterMode: (mode: ParameterMode) => void;
  onChangeWholeImageMode: (whole: boolean) => void;
  onApplyManualPreset: (preset: AutoPresetId) => void;
  onChangeStrength: (v: number) => void;
  onChangeGuidanceScale: (v: number) => void;
  onChangeSteps: (v: number) => void;
  onChangeSeed: (v: number) => void;
  onChangeModelId: (v: string) => void;
  onChangeStampPlacement: (next: StampPlacement) => void;
  onToggleClipToTargetMask: (v: boolean) => void;
  onChangeColorMatchStrength: (v: number) => void;
  onToggleGanBlendAssist: (v: boolean) => void;
  onCopySourceRegion: () => void;
  onUseTargetAsSource: () => void;
  onSelectAndPlaceStamp: (stampId: string) => void;
  onRenameStamp: (stampId: string, newName: string) => void;
  onDeleteStamp: (stampId: string) => void;
  onAutoMaskStampArea: () => void;
  onHideActiveStamp: () => void;
  onPreviewEnhance: () => void;
  onGenerate: () => void;
  onAbortGenerate: () => void;
  onRunGanTool: (tool: "lama" | "esrgan" | "gfpgan") => void;
}

const PRESETS = [
  "weathered red brick wall with natural mortar",
  "dark polished walnut wood tabletop with subtle reflections",
  "matte emerald ceramic vase with soft studio highlights",
  "golden hour warm sunlight streaming across surface",
];

const BLEND_PRESETS = [
  "blend seamlessly matching ambient lighting and natural cast shadow",
  "integrate onto surface with realistic reflections and perspective",
  "harmonize color temperature, soft edges, and depth of field",
];

const MODEL_PRESETS = [
  {
    id: "Uminosachi/realisticVisionV51_v51VAE-inpainting",
    label: "Realistic Vision v5.1 Inpaint (6GB Recommended)",
  },
  {
    id: "runwayml/stable-diffusion-inpainting",
    label: "SD 1.5 Official Inpainting (Fast)",
  },
  {
    id: "Lykon/dreamshaper-8-inpainting",
    label: "DreamShaper 8 Inpaint (Creative Realism)",
  },
];

export const PromptPanel: React.FC<PromptPanelProps> = ({
  workspaceMode,
  activeTool,
  imageSize,
  brushSize,
  brushHardness,
  featherPx,
  paddingRatio,
  rawPrompt,
  negativePrompt,
  autoEnhance,
  parameterMode,
  wholeImageMode,
  strength,
  guidanceScale,
  steps,
  seed,
  modelId,
  maskCoveragePct,
  isEnhancing,
  isGenerating,
  enhancedPreview,
  errorMsg,
  stamps,
  activeStamp,
  stampPlacement,
  clipToTargetMask,
  colorMatchStrength,
  ganBlendAssist,
  ganAssistStatus,
  lastGanRefineInfo,
  onChangeBrushSize,
  onChangeBrushHardness,
  onChangeFeatherPx,
  onChangePaddingRatio,
  onChangeRawPrompt,
  onChangeNegativePrompt,
  onToggleAutoEnhance,
  onChangeParameterMode,
  onChangeWholeImageMode,
  onApplyManualPreset,
  onChangeStrength,
  onChangeGuidanceScale,
  onChangeSteps,
  onChangeSeed,
  onChangeModelId,
  onChangeStampPlacement,
  onToggleClipToTargetMask,
  onChangeColorMatchStrength,
  onToggleGanBlendAssist,
  onCopySourceRegion,
  onUseTargetAsSource,
  onSelectAndPlaceStamp,
  onRenameStamp,
  onDeleteStamp,
  onAutoMaskStampArea,
  onHideActiveStamp,
  onPreviewEnhance,
  onGenerate,
  onAbortGenerate,
  onRunGanTool,
}) => {
  const [showAdvanced, setShowAdvanced] = React.useState(true);
  const [editingStampId, setEditingStampId] = React.useState<string | null>(null);
  const [editingName, setEditingName] = React.useState("");
  const isBlendActive = Boolean(activeStamp && stampPlacement);
  const isWholeActive = !isBlendActive && (wholeImageMode || maskCoveragePct <= 0);
  const maxImageDim = Math.max(imageSize?.width || 1000, imageSize?.height || 1000);
  const sliderMaxBrush = Math.max(800, Math.round(maxImageDim * 0.65), brushSize);
  const brushStep = Math.max(4, Math.round(brushSize * 0.15));

  return (
    <div className="space-y-4">
      {/* Selection / Brush Settings */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Selection &amp; Feathering
          </h3>
          <span className="text-[11px] font-mono text-slate-400">
            Mask: {maskCoveragePct.toFixed(1)}%
          </span>
        </div>

        {/* Always-accessible Unlimited Mask Brush & Eraser Size Section */}
        <div className="p-2.5 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-2">
          <div className="flex items-center justify-between text-xs text-purple-100">
            <span className="font-medium">
              {activeTool === "eraser" ? "Eraser Size" : "Brush / Eraser Size"}
            </span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => onChangeBrushSize(Math.max(1, brushSize - brushStep))}
                title="Decrease size ([)"
                className="w-5 h-5 rounded bg-[#1a142a] hover:bg-[#261d3d] border border-[#362958] text-xs font-bold text-purple-100 flex items-center justify-center cursor-pointer"
              >
                -
              </button>
              <div className="flex items-center bg-[#09070f] border border-[#362958] rounded px-1">
                <input
                  type="number"
                  min={1}
                  value={brushSize}
                  onChange={(e) => {
                    const v = parseInt(e.target.value, 10);
                    if (!Number.isNaN(v) && v >= 1) onChangeBrushSize(v);
                  }}
                  aria-label="Brush size in pixels"
                  className="w-12 bg-transparent font-mono text-[11px] text-purple-200 text-right focus:outline-none"
                />
                <span className="text-[10px] text-purple-400 pl-0.5">px</span>
              </div>
              <button
                type="button"
                onClick={() => onChangeBrushSize(brushSize + brushStep)}
                title="Increase size (])"
                className="w-5 h-5 rounded bg-[#1a142a] hover:bg-[#261d3d] border border-[#362958] text-xs font-bold text-purple-100 flex items-center justify-center cursor-pointer"
              >
                +
              </button>
            </div>
          </div>

          <input
            type="range"
            min={1}
            max={sliderMaxBrush}
            value={brushSize}
            onChange={(e) => onChangeBrushSize(Number(e.target.value))}
            className="w-full accent-violet-500 h-1.5"
          />

          <div className="flex items-center justify-between gap-1">
            {[16, 48, 120, 300, 600].map((sz) => (
              <button
                key={sz}
                type="button"
                onClick={() => onChangeBrushSize(sz)}
                className={`flex-1 py-0.5 rounded text-[10px] font-mono border transition cursor-pointer ${
                  brushSize === sz
                    ? "bg-violet-600/35 border-violet-400 text-purple-100 shadow-[0_0_8px_rgba(139,92,246,0.3)]"
                    : "bg-[#151022] border-[#2c2146] text-purple-300/70 hover:text-purple-100"
                }`}
              >
                {sz}
              </button>
            ))}
          </div>

          <div className="space-y-1 pt-0.5">
            <div className="flex justify-between text-[11px] text-purple-200">
              <span>Hardness</span>
              <span className="font-mono text-purple-300/70">{brushHardness}%</span>
            </div>
            <input
              type="range"
              min={10}
              max={100}
              value={brushHardness}
              onChange={(e) => onChangeBrushHardness(Number(e.target.value))}
              className="w-full accent-violet-500 h-1"
            />
          </div>

          <p className="text-[10px] text-purple-300/65">
            Shortcut: <kbd className="px-1 py-0.2 rounded bg-[#1c152e] text-purple-200">Alt</kbd> + Right-Drag left/right on canvas (up/down for hardness)
          </p>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-xs text-purple-200">
            <span>Edge Feather (Inward)</span>
            <span className="font-mono text-purple-300/70">{featherPx}px</span>
          </div>
          <input
            type="range"
            min={0}
            max={40}
            value={featherPx}
            onChange={(e) => onChangeFeatherPx(Number(e.target.value))}
            className="w-full accent-violet-500 h-1.5"
          />
        </div>
      </div>

      {/* Source Copy Mode vs Target Synthesis Mode */}
      {workspaceMode === "source" ? (
        <div className="border-t border-[#291f42] pt-3 space-y-3">
          <div className="p-3 rounded-lg bg-fuchsia-500/10 border border-fuchsia-500/30 space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-fuchsia-300">
              <Copy className="w-3.5 h-3.5" />
              Copy Region from Source
            </div>
            <p className="text-[11px] text-purple-200/85 leading-relaxed">
              Use Brush, Lasso, or Marquee on this source image to highlight the section you want to copy, then click below to paste &amp; synthesize it onto your Target Image.
            </p>
            <div className="flex flex-col gap-2 pt-1">
              <button
                type="button"
                onClick={onCopySourceRegion}
                disabled={maskCoveragePct <= 0}
                className="w-full flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg bg-gradient-to-r from-fuchsia-500 to-purple-500 hover:from-fuchsia-400 hover:to-purple-400 disabled:opacity-40 text-xs font-semibold text-white violet-cta-glow transition cursor-pointer disabled:cursor-not-allowed"
              >
                <Copy className="w-3.5 h-3.5" />
                Copy Selected Region → Target
              </button>
              <button
                type="button"
                onClick={onUseTargetAsSource}
                className="w-full py-1.5 px-2.5 rounded-lg bg-[#181228] hover:bg-[#221a38] border border-[#342754] text-[11px] text-purple-200 cursor-pointer"
              >
                Load Current Target Image as Source
              </button>
            </div>
          </div>
        </div>
      ) : (
        <>
          {/* Unlimited Stamp Library */}
          {stamps.length > 0 && (
            <div className="border-t border-[#291f42] pt-3 space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-purple-200">
                  Stamp Library ({stamps.length})
                </h3>
                <span className="text-[10px] text-purple-300/65">Unlimited • Click to place</span>
              </div>
              <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                {stamps.map((st) => {
                  const isPlaced = activeStamp?.id === st.id && Boolean(stampPlacement);
                  const isEditing = editingStampId === st.id;
                  return (
                    <div
                      key={st.id}
                      className={`p-1.5 rounded-lg border flex items-center gap-2 ${
                        isPlaced
                          ? "bg-fuchsia-500/15 border-fuchsia-400/50 shadow-[0_0_12px_rgba(217,70,239,0.2)]"
                          : "bg-[#151022] border-[#2d2247]"
                      }`}
                    >
                      <img
                        src={st.dataUrl}
                        alt={st.name}
                        className="w-8 h-8 rounded object-contain bg-black/40 border border-[#362958] shrink-0"
                      />
                      <div className="min-w-0 flex-1">
                        {isEditing ? (
                          <div className="flex items-center gap-1">
                            <input
                              type="text"
                              value={editingName}
                              onChange={(e) => setEditingName(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter" && editingName.trim()) {
                                  onRenameStamp(st.id, editingName.trim());
                                  setEditingStampId(null);
                                }
                              }}
                              autoFocus
                              className="w-full rounded bg-[#0b0813] border border-fuchsia-400/60 px-1.5 py-0.5 text-[11px] text-purple-50 focus:outline-none"
                            />
                            <button
                              type="button"
                              onClick={() => {
                                if (editingName.trim()) {
                                  onRenameStamp(st.id, editingName.trim());
                                }
                                setEditingStampId(null);
                              }}
                              className="p-0.5 rounded bg-fuchsia-500 text-slate-950 cursor-pointer"
                            >
                              <Check className="w-3 h-3" />
                            </button>
                          </div>
                        ) : (
                          <>
                            <p className="text-[11px] font-medium text-purple-100 truncate">
                              {st.name}
                            </p>
                            <p className="text-[10px] text-purple-300/65">
                              {st.width}×{st.height}px
                            </p>
                          </>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          isPlaced ? onHideActiveStamp() : onSelectAndPlaceStamp(st.id)
                        }
                        className={`px-2 py-1 rounded text-[10px] font-medium border cursor-pointer shrink-0 ${
                          isPlaced
                            ? "bg-fuchsia-500 text-slate-950 border-fuchsia-400"
                            : "bg-[#1f1733] hover:bg-[#2a2044] text-fuchsia-200 border-[#3d2f63]"
                        }`}
                      >
                        {isPlaced ? "Placed" : "Place"}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingStampId(st.id);
                          setEditingName(st.name);
                        }}
                        title="Rename stamp"
                        className="p-1 rounded hover:bg-[#271e3f] text-purple-300/70 hover:text-purple-100 cursor-pointer"
                      >
                        <Pencil className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteStamp(st.id)}
                        title="Delete stamp"
                        className="p-1 rounded hover:bg-rose-500/20 text-purple-300/70 hover:text-rose-300 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {isBlendActive && activeStamp && stampPlacement && (
            <div className="border-t border-[#291f42] pt-3 space-y-2.5">
              <div className="p-2.5 rounded-lg bg-fuchsia-500/10 border border-fuchsia-500/30 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-fuchsia-200 truncate">
                      Active: {activeStamp.name}
                    </p>
                    <p className="text-[10px] text-purple-300/70">
                      Drag corners to resize • Top ↻ or Alt+Corner to rotate
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={onHideActiveStamp}
                    title="Hide stamp from canvas (keeps in Stamp Library)"
                    className="px-2 py-0.5 rounded bg-[#1d1530] hover:bg-[#2a1f45] text-[10px] text-purple-200 cursor-pointer"
                  >
                    Hide
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2 text-[11px]">
                  <div className="space-y-1">
                    <div className="flex justify-between text-purple-200">
                      <span>Rotate</span>
                      <span className="font-mono">{stampPlacement.rotationDeg}°</span>
                    </div>
                    <input
                      type="range"
                      min={-180}
                      max={180}
                      value={stampPlacement.rotationDeg}
                      onChange={(e) =>
                        onChangeStampPlacement({
                          ...stampPlacement,
                          rotationDeg: Number(e.target.value),
                        })
                      }
                      className="w-full accent-fuchsia-400 h-1"
                    />
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-purple-200">
                      <span>Color Match</span>
                      <span className="font-mono">{Math.round(colorMatchStrength * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={Math.round(colorMatchStrength * 100)}
                      onChange={(e) =>
                        onChangeColorMatchStrength(Number(e.target.value) / 100)
                      }
                      className="w-full accent-fuchsia-400 h-1"
                    />
                  </div>
                </div>

                <label className="flex items-center gap-1.5 text-[11px] text-purple-100 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={clipToTargetMask}
                    onChange={(e) => onToggleClipToTargetMask(e.target.checked)}
                    className="accent-fuchsia-400 rounded"
                  />
                  Paste strictly inside Target Mask (if painted)
                </label>

                <div className="bg-[#161026] border border-violet-500/40 rounded-lg p-2 space-y-1">
                  <label className="flex items-center justify-between gap-2 text-[11px] text-purple-100 cursor-pointer">
                    <span className="flex items-center gap-1.5 font-medium">
                      <input
                        type="checkbox"
                        checked={ganBlendAssist}
                        onChange={(e) => onToggleGanBlendAssist(e.target.checked)}
                        className="accent-violet-500 rounded"
                      />
                      GAN Blend Assist
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-violet-500/20 border border-violet-400/40 text-[9px] font-medium text-violet-200">
                      Llama 3.2 + GFPGAN + LaMa
                    </span>
                  </label>
                  <p className="text-[10px] text-purple-300/75 leading-snug">
                    Auto-tunes blend parameters, restores masked faces with GFPGAN, and cleans edge seams with LaMa.
                  </p>
                </div>

                <button
                  type="button"
                  onClick={onAutoMaskStampArea}
                  className="w-full flex items-center justify-center gap-1 py-1 px-2 rounded bg-[#181228] hover:bg-[#241b3b] border border-fuchsia-500/35 text-[11px] text-fuchsia-200 cursor-pointer"
                >
                  <Layers className="w-3 h-3" />
                  Paint Target Mask from Stamp Shape
                </button>
              </div>
            </div>
          )}

          {/* Generative Prompt Section */}
          <div className="border-t border-[#291f42] pt-3 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-purple-200">
                {isBlendActive ? "Interaction & Blend Prompt" : "Generative Prompt"}
              </h3>
              <label className="flex items-center gap-1.5 text-[11px] text-purple-200/85 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoEnhance}
                  onChange={(e) => onToggleAutoEnhance(e.target.checked)}
                  className="accent-violet-500 rounded"
                />
                Ollama 3.2 Enhance
              </label>
            </div>

            {!isBlendActive && (
              <div className="flex items-center bg-[#0b0813] p-0.5 rounded-lg border border-[#2a2042] text-[11px]">
                <button
                  type="button"
                  onClick={() => onChangeWholeImageMode(false)}
                  disabled={maskCoveragePct <= 0}
                  title={
                    maskCoveragePct <= 0
                      ? "Paint or draw a selection first to edit only a masked area"
                      : "Edit only the painted mask region"
                  }
                  className={`flex-1 py-1 rounded-md font-medium transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                    !isWholeActive
                      ? "bg-violet-600 text-white shadow-[0_0_10px_rgba(139,92,246,0.4)]"
                      : "text-purple-300/70 hover:text-purple-100"
                  }`}
                >
                  Selected Mask ({maskCoveragePct.toFixed(1)}%)
                </button>
                <button
                  type="button"
                  onClick={() => onChangeWholeImageMode(true)}
                  className={`flex-1 py-1 rounded-md font-medium transition cursor-pointer ${
                    isWholeActive
                      ? "bg-purple-600 text-white shadow-[0_0_10px_rgba(147,51,234,0.4)]"
                      : "text-purple-300/70 hover:text-purple-100"
                  }`}
                >
                  Whole Image (No Mask)
                </button>
              </div>
            )}

            <textarea
              rows={3}
              value={rawPrompt}
              onChange={(e) => onChangeRawPrompt(e.target.value)}
              placeholder={
                isBlendActive
                  ? "Describe how the copied region and target area should interact (e.g., 'blend naturally matching studio lighting, perspective, and cast shadow on desk')..."
                  : isWholeActive
                    ? "Describe how to edit the whole image (e.g., 'transform into warm golden hour sunset with dramatic clouds and soft glow')..."
                    : "Describe realistic change inside selected region (e.g., 'add a bright glowing full moon with craters in the sunset sky')..."
              }
              className="w-full rounded-lg bg-[#0b0813] border border-[#2f234b] focus:border-violet-400 focus:outline-none p-2.5 text-xs text-purple-50 placeholder-purple-400/45 resize-none"
            />

            <div className="flex flex-wrap gap-1">
              {(isBlendActive ? BLEND_PRESETS : PRESETS).map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => onChangeRawPrompt(preset)}
                  className="px-2 py-0.5 rounded bg-[#161124] hover:bg-[#221938] border border-[#2f234b] text-[10px] text-purple-200/85 truncate max-w-full cursor-pointer"
                >
                  {preset}
                </button>
              ))}
            </div>

            <div className="flex gap-2">
              <button
                type="button"
                onClick={onPreviewEnhance}
                disabled={!rawPrompt.trim() || isEnhancing || isGenerating}
                className="flex-1 flex items-center justify-center gap-1.5 py-2 px-2.5 rounded-lg bg-[#1a132b] hover:bg-[#261c3f] disabled:opacity-45 border border-[#3a2c5b] text-xs font-medium text-purple-200 transition cursor-pointer disabled:cursor-not-allowed"
              >
                {isEnhancing ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Wand2 className="w-3.5 h-3.5 text-violet-400" />
                )}
                Refine w/ Llama 3.2
              </button>

              <button
                type="button"
                onClick={onGenerate}
                disabled={!rawPrompt.trim() || isGenerating}
                className={`flex-[1.3] flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg disabled:opacity-45 text-xs font-semibold text-white violet-cta-glow border border-purple-400/25 transition cursor-pointer disabled:cursor-not-allowed ${
                  isBlendActive
                    ? "bg-gradient-to-r from-fuchsia-600 to-violet-600 hover:from-fuchsia-500 hover:to-violet-500"
                    : "bg-gradient-to-r from-violet-600 to-purple-600 hover:from-violet-500 hover:to-purple-500"
                }`}
              >
                {isGenerating ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Sparkles className="w-3.5 h-3.5" />
                )}
                {isGenerating
                  ? isBlendActive
                    ? "Synthesizing..."
                    : isWholeActive
                      ? "Editing Image..."
                      : "Inpainting..."
                  : isBlendActive
                    ? "Synthesize Blend"
                    : isWholeActive
                      ? "Edit Full Image"
                      : "Generate Area"}
              </button>
            </div>

            {isGenerating && (
              <div className="flex items-center justify-between gap-2 p-2 rounded-lg bg-violet-500/10 border border-violet-500/30">
                <p className="text-[11px] text-purple-200">
                  {isBlendActive && ganBlendAssist && ganAssistStatus
                    ? ganAssistStatus
                    : `Running GPU ${
                        isBlendActive
                          ? "blend synthesis"
                          : isWholeActive
                            ? "whole-image transformation"
                            : "regional inpainting"
                      }...`}
                </p>
                <button
                  type="button"
                  onClick={onAbortGenerate}
                  className="flex items-center gap-1 px-2 py-1 rounded bg-rose-600 hover:bg-rose-500 text-[11px] font-semibold text-white cursor-pointer shrink-0"
                >
                  <StopCircle className="w-3.5 h-3.5" />
                  Stop
                </button>
              </div>
            )}

            {/* Instant GAN Tools (LaMa Magic Eraser, Real-ESRGAN, GFPGAN) */}
            <div className="pt-1 space-y-1.5">
              <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-purple-300/75">
                <span>Instant GAN Tools</span>
                <span>Co-loaded • Fast</span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  onClick={() => onRunGanTool("lama")}
                  disabled={isGenerating || maskCoveragePct <= 0}
                  title={
                    maskCoveragePct <= 0
                      ? "Paint a mask over the object you want to erase"
                      : "Erase masked object cleanly with LaMa GAN (no prompt needed)"
                  }
                  className="flex items-center justify-center gap-1 py-1.5 px-1.5 rounded-lg bg-[#181228] hover:bg-[#241b3b] disabled:opacity-40 border border-[#342754] text-[10px] font-medium text-purple-100 cursor-pointer disabled:cursor-not-allowed"
                >
                  <Eraser className="w-3 h-3 text-fuchsia-400" />
                  Magic Erase
                </button>
                <button
                  type="button"
                  onClick={() => onRunGanTool("gfpgan")}
                  disabled={isGenerating}
                  title="Restore sharp facial details with GFPGAN"
                  className="flex items-center justify-center gap-1 py-1.5 px-1.5 rounded-lg bg-[#181228] hover:bg-[#241b3b] disabled:opacity-40 border border-[#342754] text-[10px] font-medium text-purple-100 cursor-pointer disabled:cursor-not-allowed"
                >
                  <UserCheck className="w-3 h-3 text-violet-400" />
                  Face Detail
                </button>
                <button
                  type="button"
                  onClick={() => onRunGanTool("esrgan")}
                  disabled={isGenerating}
                  title="Upscale 2× with Real-ESRGAN"
                  className="flex items-center justify-center gap-1 py-1.5 px-1.5 rounded-lg bg-[#181228] hover:bg-[#241b3b] disabled:opacity-40 border border-[#342754] text-[10px] font-medium text-purple-100 cursor-pointer disabled:cursor-not-allowed"
                >
                  <ArrowUpRight className="w-3 h-3 text-emerald-400" />
                  Upscale 2×
                </button>
              </div>
            </div>

            {isWholeActive && !isGenerating && (
              <p className="text-[10px] text-purple-300/75">
                No mask selected — prompt will transform the full image directly (or paint a mask to edit only a specific region).
              </p>
            )}

        {errorMsg && (
          <div className="p-2 rounded bg-rose-500/15 border border-rose-500/35 text-[11px] text-rose-200">
            {errorMsg}
          </div>
        )}

        {enhancedPreview && (
          <div className="p-2.5 rounded-lg bg-[#0d0a16] border border-violet-500/35 space-y-1.5">
            <div className="flex items-center justify-between text-[10px]">
              <span className="font-semibold text-violet-300 uppercase">
                {enhancedPreview.enhancedBy === "ollama"
                  ? "Llama 3.2 Refined Prompt"
                  : "Fallback Photoreal Prompt"}
              </span>
              <span className="text-purple-300/70">
                Str {enhancedPreview.recommendedStrength.toFixed(2)} • CFG{" "}
                {enhancedPreview.recommendedGuidance.toFixed(1)}
              </span>
            </div>
            <p className="text-[11px] text-purple-100 leading-relaxed">
              {enhancedPreview.positivePrompt}
            </p>
            {enhancedPreview.warning && (
              <p className="text-[10px] text-amber-300">{enhancedPreview.warning}</p>
            )}
          </div>
        )}

        {workspaceMode === "target" && lastGanRefineInfo && (
          <div className="p-2.5 rounded-lg bg-[#0d0a16] border border-fuchsia-500/35 space-y-1.5">
            <div className="flex items-center justify-between text-[10px]">
              <span className="font-semibold text-fuchsia-300 uppercase">
                GAN Blend Refinement
              </span>
              <span className="font-mono text-purple-300/70">
                {lastGanRefineInfo.elapsedMs}ms
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5 text-[10px]">
              <span
                className={`px-1.5 py-0.5 rounded border ${
                  lastGanRefineInfo.gfpganApplied && lastGanRefineInfo.facesDetected > 0
                    ? "bg-violet-500/20 border-violet-400/40 text-violet-200"
                    : "bg-[#151022] border-[#2c2146] text-purple-300/70"
                }`}
              >
                {lastGanRefineInfo.gfpganApplied && lastGanRefineInfo.facesDetected > 0
                  ? `GFPGAN: ${lastGanRefineInfo.facesDetected} face(s) enhanced`
                  : "GFPGAN: No faces detected"}
              </span>
              <span
                className={`px-1.5 py-0.5 rounded border ${
                  lastGanRefineInfo.lamaApplied
                    ? "bg-fuchsia-500/20 border-fuchsia-400/40 text-fuchsia-200"
                    : "bg-[#151022] border-[#2c2146] text-purple-300/70"
                }`}
              >
                {lastGanRefineInfo.lamaApplied ? "LaMa Edge Cleanup" : "LaMa Skipped"}
              </span>
              {lastGanRefineInfo.presetLabel && (
                <span className="px-1.5 py-0.5 rounded bg-purple-500/15 border border-purple-400/30 text-purple-200">
                  {lastGanRefineInfo.presetLabel}
                </span>
              )}
            </div>
            {lastGanRefineInfo.reasoning && (
              <p className="text-[10px] text-purple-200/80 leading-relaxed">
                {lastGanRefineInfo.reasoning}
              </p>
            )}
          </div>
        )}
      </div>

      {/* Diffusers GPU Parameters: Auto vs Manual + Explanations */}
      <div className="border-t border-[#291f42] pt-2">
        <div className="flex items-center justify-between py-1">
          <button
            type="button"
            onClick={() => setShowAdvanced(!showAdvanced)}
            className="flex items-center gap-1 text-xs font-medium text-purple-200 hover:text-white cursor-pointer"
          >
            <span>Diffusers GPU Parameters</span>
            {showAdvanced ? (
              <ChevronUp className="w-3.5 h-3.5" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" />
            )}
          </button>

          <div className="flex items-center bg-[#0b0813] p-0.5 rounded border border-[#2a2042] text-[10px]">
            <button
              type="button"
              onClick={() => onChangeParameterMode("auto")}
              className={`px-2 py-0.5 rounded font-medium cursor-pointer ${
                parameterMode === "auto"
                  ? "bg-violet-600 text-white shadow-[0_0_8px_rgba(139,92,246,0.4)]"
                  : "text-purple-300/70 hover:text-purple-100"
              }`}
            >
              Auto
            </button>
            <button
              type="button"
              onClick={() => onChangeParameterMode("manual")}
              className={`px-2 py-0.5 rounded font-medium cursor-pointer ${
                parameterMode === "manual"
                  ? "bg-purple-600 text-white shadow-[0_0_8px_rgba(147,51,234,0.4)]"
                  : "text-purple-300/70 hover:text-purple-100"
              }`}
            >
              Manual
            </button>
          </div>
        </div>

        {showAdvanced && (
          <div className="mt-2 space-y-2.5 text-xs">
            {parameterMode === "auto" ? (
              <div className="p-2.5 rounded-lg bg-violet-500/10 border border-violet-500/35 space-y-1.5 text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-violet-200">
                    {enhancedPreview?.presetLabel ||
                      (isBlendActive
                        ? "Auto: Prompt-Tailored Blend"
                        : "Auto: Prompt-Tailored Inpaint")}
                  </span>
                </div>
                <p className="text-purple-200/85 leading-relaxed">
                  {enhancedPreview?.reasoning ||
                    "Automatically selects strength, CFG, feathering, and color matching from your prompt. Exact/no-morph prompts use 0.00 AI morphing (LAB + Multi-Band Blend)."}
                </p>
                <p className="text-[10px] font-mono text-violet-300/90">
                  Str {strength.toFixed(2)} • CFG {guidanceScale.toFixed(1)} • Steps {steps} • Feather{" "}
                  {featherPx}px
                </p>
              </div>
            ) : (
              <div className="space-y-1.5">
                <span className="text-[10px] text-purple-300/70">Quick Manual Presets:</span>
                <div className="flex flex-wrap gap-1">
                  <button
                    type="button"
                    onClick={() => onApplyManualPreset("exact_blend")}
                    className="px-2 py-0.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-fuchsia-500/35 text-[10px] text-fuchsia-200 cursor-pointer"
                  >
                    Exact Blend (0.00)
                  </button>
                  <button
                    type="button"
                    onClick={() => onApplyManualPreset("natural_harmonize")}
                    className="px-2 py-0.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-violet-500/35 text-[10px] text-violet-200 cursor-pointer"
                  >
                    Natural Polish (0.22)
                  </button>
                  <button
                    type="button"
                    onClick={() => onApplyManualPreset("realistic_replace")}
                    className="px-2 py-0.5 rounded bg-[#181228] hover:bg-[#241b3b] border border-purple-500/35 text-[10px] text-purple-200 cursor-pointer"
                  >
                    Full Replace (0.82)
                  </button>
                </div>
              </div>
            )}

            <div className="space-y-1">
              <label className="text-purple-300/75 text-[11px]">Inpainting Checkpoint</label>
              <select
                value={modelId}
                onChange={(e) => onChangeModelId(e.target.value)}
                className="w-full rounded bg-[#0b0813] border border-[#2f234b] p-1.5 text-[11px] text-purple-100"
              >
                {MODEL_PRESETS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1">
              <label className="text-purple-300/75 text-[11px]">Negative Prompt (Artifacts to Avoid)</label>
              <input
                type="text"
                value={negativePrompt}
                onChange={(e) => onChangeNegativePrompt(e.target.value)}
                disabled={parameterMode === "auto"}
                className="w-full rounded bg-[#0b0813] border border-[#2f234b] disabled:opacity-60 px-2 py-1 text-[11px] text-purple-100"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-[11px] text-purple-200">
                <span>Denoising / AI Polish Strength</span>
                <span className="font-mono">{strength.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={isBlendActive ? 0.0 : 0.25}
                max={isBlendActive ? 0.75 : 1.0}
                step={0.01}
                value={strength}
                disabled={parameterMode === "auto"}
                onChange={(e) => onChangeStrength(Number(e.target.value))}
                className="w-full accent-violet-500 disabled:opacity-55 h-1.5"
              />
              <p className="text-[10px] text-purple-300/55">
                0.00 = exact LAB + pyramid blend (zero morphing); 0.22 = subtle lighting polish; 0.80+ = full AI regeneration.
              </p>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-[11px] text-purple-200">
                <span>Guidance Scale (CFG)</span>
                <span className="font-mono">{guidanceScale.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={3}
                max={14}
                step={0.5}
                value={guidanceScale}
                disabled={parameterMode === "auto"}
                onChange={(e) => onChangeGuidanceScale(Number(e.target.value))}
                className="w-full accent-violet-500 disabled:opacity-55 h-1.5"
              />
              <p className="text-[10px] text-purple-300/55">
                How strictly the GPU model follows your text prompt (6.5–8.0 keeps natural realism).
              </p>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div className="space-y-1">
                <label className="text-[11px] text-purple-300/75">Steps ({steps})</label>
                <input
                  type="range"
                  min={15}
                  max={45}
                  value={steps}
                  disabled={parameterMode === "auto"}
                  onChange={(e) => onChangeSteps(Number(e.target.value))}
                  className="w-full accent-violet-500 disabled:opacity-55 h-1.5"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-purple-300/75">
                  Context Pad ({Math.round(paddingRatio * 100)}%)
                </label>
                <input
                  type="range"
                  min={0.15}
                  max={0.65}
                  step={0.05}
                  value={paddingRatio}
                  onChange={(e) => onChangePaddingRatio(Number(e.target.value))}
                  className="w-full accent-violet-500 h-1.5"
                />
              </div>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-purple-300/75">
                Seed (-1 = Random, fixed = repeatable)
              </label>
              <input
                type="number"
                value={seed}
                onChange={(e) => onChangeSeed(Number(e.target.value))}
                className="w-full rounded bg-[#0b0813] border border-[#2f234b] px-2 py-1 text-[11px] text-purple-100 font-mono"
              />
            </div>
          </div>
        )}
      </div>
        </>
      )}
    </div>
  );
};
