import React from "react";
import { Eye, EyeOff, Layers, RotateCcw, Sparkles, Trash2 } from "lucide-react";
import { EditLayer } from "../types";

interface LayerPanelProps {
  baseImageUrl: string;
  layers: EditLayer[];
  onToggleLayerVisibility: (id: string) => void;
  onChangeLayerOpacity: (id: string, opacity: number) => void;
  onDeleteLayer: (id: string) => void;
  onResetAllLayers: () => void;
}

export const LayerPanel: React.FC<LayerPanelProps> = ({
  baseImageUrl,
  layers,
  onToggleLayerVisibility,
  onChangeLayerOpacity,
  onDeleteLayer,
  onResetAllLayers,
}) => {
  return (
    <div className="border-t border-[#291f42] pt-3">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-purple-200">
          <Layers className="w-3.5 h-3.5 text-violet-400" />
          Layers &amp; Edits ({layers.length})
        </div>
        {layers.length > 0 && (
          <button
            onClick={onResetAllLayers}
            title="Clear all generative edit layers"
            className="flex items-center gap-1 text-[11px] text-purple-300/70 hover:text-rose-300 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            Reset
          </button>
        )}
      </div>

      <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
        {[...layers].reverse().map((layer) => (
          <div
            key={layer.id}
            className="p-2 rounded-lg bg-[#161124] border border-[#2d2247] space-y-1.5"
          >
            <div className="flex items-center gap-2">
              <img
                src={layer.imageUrl}
                alt={layer.name}
                className="w-9 h-9 rounded object-cover border border-[#3a2c5b] shrink-0"
              />
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1">
                  <Sparkles className="w-3 h-3 text-violet-400 shrink-0" />
                  <p className="text-xs font-medium text-purple-50 truncate">
                    {layer.rawPrompt}
                  </p>
                </div>
                <p className="text-[10px] text-purple-300/65 truncate">
                  Seed {layer.seed} • {layer.elapsedMs}ms • {layer.enhancedBy}
                </p>
              </div>
              <button
                onClick={() => onToggleLayerVisibility(layer.id)}
                className="p-1 rounded hover:bg-[#251c3b] text-purple-200 cursor-pointer"
                title={layer.visible ? "Hide layer" : "Show layer"}
              >
                {layer.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5 text-purple-400/50" />}
              </button>
              <button
                onClick={() => onDeleteLayer(layer.id)}
                className="p-1 rounded hover:bg-rose-500/20 text-purple-300/70 hover:text-rose-300 cursor-pointer"
                title="Delete layer"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="flex items-center gap-2">
              <span className="text-[10px] text-purple-300/65 w-11">Opacity</span>
              <input
                type="range"
                min={0}
                max={100}
                value={Math.round(layer.opacity * 100)}
                onChange={(e) =>
                  onChangeLayerOpacity(layer.id, Number(e.target.value) / 100)
                }
                className="flex-1 accent-violet-500 h-1"
              />
              <span className="text-[10px] font-mono text-purple-200 w-8 text-right">
                {Math.round(layer.opacity * 100)}%
              </span>
            </div>
          </div>
        ))}

        {/* Original Base Image Layer */}
        <div className="p-2 rounded-lg bg-[#120d1d] border border-[#261d3d] flex items-center gap-2">
          {baseImageUrl && (
            <img
              src={baseImageUrl}
              alt="Base Layer"
              className="w-9 h-9 rounded object-cover border border-[#342754]"
            />
          )}
          <div className="min-w-0 flex-1">
            <p className="text-xs font-medium text-purple-100">Original Image</p>
            <p className="text-[10px] text-purple-300/65">Protected Base Layer (Locked)</p>
          </div>
        </div>
      </div>
    </div>
  );
};
