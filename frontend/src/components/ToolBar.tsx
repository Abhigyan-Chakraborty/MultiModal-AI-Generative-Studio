import React from "react";
import {
  Brush,
  Circle,
  Eraser,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Hand,
  Lasso,
  Square,
  Trash2,
} from "lucide-react";
import { SelectionMode, ToolType } from "../types";

interface ToolBarProps {
  activeTool: ToolType;
  selectionMode: SelectionMode;
  showMaskOverlay: boolean;
  onSelectTool: (tool: ToolType) => void;
  onToggleSelectionMode: (mode: SelectionMode) => void;
  onToggleMaskOverlay: () => void;
  onInvertMask: () => void;
  onClearMask: () => void;
}

const TOOLS: Array<{ id: ToolType; label: string; shortcut: string; icon: React.ReactNode }> = [
  { id: "brush", label: "Brush Mask", shortcut: "B", icon: <Brush className="w-4 h-4" /> },
  { id: "eraser", label: "Eraser Mask", shortcut: "E", icon: <Eraser className="w-4 h-4" /> },
  { id: "lasso", label: "Lasso Select", shortcut: "L", icon: <Lasso className="w-4 h-4" /> },
  { id: "rect", label: "Rectangle Marquee", shortcut: "M", icon: <Square className="w-4 h-4" /> },
  { id: "ellipse", label: "Ellipse Marquee", shortcut: "O", icon: <Circle className="w-4 h-4" /> },
  { id: "pan", label: "Pan Canvas", shortcut: "H", icon: <Hand className="w-4 h-4" /> },
];

export const ToolBar: React.FC<ToolBarProps> = ({
  activeTool,
  selectionMode,
  showMaskOverlay,
  onSelectTool,
  onToggleSelectionMode,
  onToggleMaskOverlay,
  onInvertMask,
  onClearMask,
}) => {
  return (
    <aside className="w-13 bg-[#110d1b] border-r border-[#291f42] py-3 flex flex-col items-center justify-between shrink-0">
      <div className="flex flex-col items-center gap-1.5">
        {TOOLS.map((t) => {
          const active = activeTool === t.id;
          return (
            <button
              key={t.id}
              onClick={() => onSelectTool(t.id)}
              title={`${t.label} (${t.shortcut})`}
              className={`w-9 h-9 rounded-lg flex items-center justify-center transition cursor-pointer ${
                active
                  ? "bg-gradient-to-br from-violet-600 to-purple-600 text-white shadow-[0_0_14px_rgba(139,92,246,0.5)] border border-purple-400/35"
                  : "text-purple-300/65 hover:text-purple-100 hover:bg-[#1e1730]"
              }`}
            >
              {t.icon}
            </button>
          );
        })}

        <div className="w-7 h-px bg-[#291f42] my-1.5" />

        {/* Add vs Subtract Selection mode for Lasso/Marquee */}
        <button
          onClick={() =>
            onToggleSelectionMode(selectionMode === "add" ? "subtract" : "add")
          }
          title={`Selection Mode: ${selectionMode === "add" ? "Add (+)" : "Subtract (-)"}`}
          className={`w-9 h-8 rounded-md text-xs font-bold border transition cursor-pointer ${
            selectionMode === "add"
              ? "bg-[#171226] border-[#332752] text-emerald-400"
              : "bg-rose-500/15 border-rose-500/40 text-rose-300"
          }`}
        >
          {selectionMode === "add" ? "+Add" : "-Sub"}
        </button>
      </div>

      <div className="flex flex-col items-center gap-1.5">
        <button
          onClick={onToggleMaskOverlay}
          title="Toggle Mask Overlay (\\)"
          className={`w-9 h-9 rounded-lg flex items-center justify-center transition cursor-pointer ${
            showMaskOverlay
              ? "bg-fuchsia-500/20 text-fuchsia-300 border border-fuchsia-500/35 shadow-[0_0_10px_rgba(217,70,239,0.25)]"
              : "text-purple-300/65 hover:text-purple-100 hover:bg-[#1e1730]"
          }`}
        >
          {showMaskOverlay ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
        </button>

        <button
          onClick={onInvertMask}
          title="Invert Selection Mask"
          className="w-9 h-9 rounded-lg flex items-center justify-center text-purple-300/65 hover:text-purple-100 hover:bg-[#1e1730] transition cursor-pointer"
        >
          <FlipHorizontal2 className="w-4 h-4" />
        </button>

        <button
          onClick={onClearMask}
          title="Clear Selection Mask"
          className="w-9 h-9 rounded-lg flex items-center justify-center text-purple-300/65 hover:text-rose-300 hover:bg-rose-500/15 transition cursor-pointer"
        >
          <Trash2 className="w-4 h-4" />
        </button>
      </div>
    </aside>
  );
};
