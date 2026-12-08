import React, {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import {
  CopiedStamp,
  EditLayer,
  SelectionMode,
  StampPlacement,
  ToolType,
} from "../types";

export interface CanvasWorkspaceHandle {
  exportMaskB64: () => string | null;
  exportCompositeImageB64: (format?: "png" | "jpeg" | "webp") => string | null;
  exportSelectedCutout: () => { dataUrl: string; width: number; height: number } | null;
  fillMaskFromStamp: (stamp: CopiedStamp, placement: StampPlacement) => void;
  clearMask: () => void;
  invertMask: () => void;
  undoMask: () => void;
  redoMask: () => void;
  fitToScreen: () => void;
}

interface CanvasWorkspaceProps {
  baseImageUrl: string;
  layers: EditLayer[];
  activeTool: ToolType;
  selectionMode: SelectionMode;
  brushSize: number;
  brushHardness: number;
  showMaskOverlay: boolean;
  compareMode: boolean;
  zoom: number;
  activeStamp?: CopiedStamp | null;
  stampPlacement?: StampPlacement | null;
  onStampPlacementChange?: (next: StampPlacement) => void;
  onBrushSizeChange?: (nextSize: number) => void;
  onBrushHardnessChange?: (nextHardness: number) => void;
  onZoomChange: (zoom: number) => void;
  onImageLoaded: (dims: { width: number; height: number }) => void;
  onMaskStatsChange: (coveragePct: number, canUndo: boolean, canRedo: boolean) => void;
  onDropImageFile: (file: File) => void;
}

interface Point {
  x: number;
  y: number;
}

const MAX_HISTORY = 25;

export const CanvasWorkspace = forwardRef<CanvasWorkspaceHandle, CanvasWorkspaceProps>(
  (
    {
      baseImageUrl,
      layers,
      activeTool,
      selectionMode,
      brushSize,
      brushHardness,
      showMaskOverlay,
      compareMode,
      zoom,
      activeStamp,
      stampPlacement,
      onStampPlacementChange,
      onBrushSizeChange,
      onBrushHardnessChange,
      onZoomChange,
      onImageLoaded,
      onMaskStatsChange,
      onDropImageFile,
    },
    ref
  ) => {
    const containerRef = useRef<HTMLDivElement>(null);
    const displayCanvasRef = useRef<HTMLCanvasElement>(null);
    const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const tintCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const baseImgRef = useRef<HTMLImageElement | null>(null);
    const layerImagesRef = useRef<Map<string, HTMLImageElement>>(new Map());
    const stampDragRef = useRef<{
      mode: "move" | "resize-br" | "resize-tl" | "resize-tr" | "resize-bl" | "rotate";
      startX: number;
      startY: number;
      centerScreenX: number;
      centerScreenY: number;
      startAngleDeg: number;
      origin: StampPlacement;
    } | null>(null);
    const brushResizeRef = useRef<{
      startX: number;
      startY: number;
      startSize: number;
      startHardness: number;
      anchorPt: Point;
    } | null>(null);

    const [imgSize, setImgSize] = useState<{ width: number; height: number } | null>(null);
    const [pan, setPan] = useState<Point>({ x: 0, y: 0 });
    const [spacePressed, setSpacePressed] = useState(false);
    const [splitRatio, setSplitRatio] = useState(0.5);
    const [hoverPoint, setHoverPoint] = useState<Point | null>(null);
    const [isResizingBrush, setIsResizingBrush] = useState(false);

    const historyRef = useRef<ImageData[]>([]);
    const historyIndexRef = useRef<number>(-1);

    const isDrawingRef = useRef(false);
    const isPanningRef = useRef(false);
    const isDraggingSplitRef = useRef(false);
    const panStartRef = useRef<Point>({ x: 0, y: 0 });
    const panOriginRef = useRef<Point>({ x: 0, y: 0 });
    const lastPtRef = useRef<Point | null>(null);
    const dragStartPtRef = useRef<Point | null>(null);
    const lassoPointsRef = useRef<Point[]>([]);
    const shapeCurrentPtRef = useRef<Point | null>(null);

    const computeCoverage = useCallback(() => {
      const maskCanvas = maskCanvasRef.current;
      if (!maskCanvas) return 0;
      const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return 0;
      const { data } = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
      let active = 0;
      const total = maskCanvas.width * maskCanvas.height;
      for (let i = 3; i < data.length; i += 4) {
        if (data[i] > 10) active++;
      }
      return total > 0 ? (active / total) * 100 : 0;
    }, []);

    const notifyStats = useCallback(() => {
      const pct = computeCoverage();
      const idx = historyIndexRef.current;
      const len = historyRef.current.length;
      onMaskStatsChange(pct, idx > 0, idx >= 0 && idx < len - 1);
    }, [computeCoverage, onMaskStatsChange]);

    const pushHistory = useCallback(() => {
      const maskCanvas = maskCanvasRef.current;
      if (!maskCanvas) return;
      const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return;
      const snapshot = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
      const next = historyRef.current.slice(0, historyIndexRef.current + 1);
      next.push(snapshot);
      if (next.length > MAX_HISTORY) {
        next.shift();
      }
      historyRef.current = next;
      historyIndexRef.current = next.length - 1;
      notifyStats();
    }, [notifyStats]);

    const fitToScreen = useCallback(
      (dims?: { width: number; height: number }) => {
        const size = dims || imgSize;
        const container = containerRef.current;
        if (!size || !container) return;
        const rect = container.getBoundingClientRect();
        const pad = 48;
        const scale = Math.min(
          (rect.width - pad) / size.width,
          (rect.height - pad) / size.height,
          1.25
        );
        const clamped = Math.max(0.15, Math.min(2, Number(scale.toFixed(2))));
        onZoomChange(clamped);
        setPan({ x: 0, y: 0 });
      },
      [imgSize, onZoomChange]
    );

    const drawCanvas = useCallback(() => {
      const display = displayCanvasRef.current;
      const baseImg = baseImgRef.current;
      const maskCanvas = maskCanvasRef.current;
      if (!display || !baseImg || !imgSize) return;

      const ctx = display.getContext("2d");
      if (!ctx) return;

      ctx.clearRect(0, 0, display.width, display.height);
      // 1. Draw Original Base
      ctx.drawImage(baseImg, 0, 0, imgSize.width, imgSize.height);

      // 2. Draw visible generative edit layers (respecting Before/After split mode)
      const visibleLayers = layers.filter((l) => l.visible && l.opacity > 0);
      if (visibleLayers.length > 0) {
        ctx.save();
        if (compareMode) {
          const splitX = Math.round(imgSize.width * splitRatio);
          ctx.beginPath();
          ctx.rect(splitX, 0, imgSize.width - splitX, imgSize.height);
          ctx.clip();
        }
        for (const layer of visibleLayers) {
          const layerImg = layerImagesRef.current.get(layer.id);
          if (layerImg) {
            ctx.globalAlpha = layer.opacity;
            ctx.drawImage(layerImg, 0, 0, imgSize.width, imgSize.height);
          }
        }
        ctx.restore();
      }

      // 3. Draw ruby mask overlay
      if (showMaskOverlay && maskCanvas) {
        if (!tintCanvasRef.current) {
          tintCanvasRef.current = document.createElement("canvas");
        }
        const tint = tintCanvasRef.current;
        if (tint.width !== imgSize.width || tint.height !== imgSize.height) {
          tint.width = imgSize.width;
          tint.height = imgSize.height;
        }
        const tctx = tint.getContext("2d");
        if (tctx) {
          tctx.clearRect(0, 0, tint.width, tint.height);
          tctx.drawImage(maskCanvas, 0, 0);
          tctx.globalCompositeOperation = "source-in";
          tctx.fillStyle = "rgba(244, 63, 94, 0.48)";
          tctx.fillRect(0, 0, tint.width, tint.height);
          tctx.globalCompositeOperation = "source-over";
          ctx.drawImage(tint, 0, 0);
        }
      }

      // 4. Draw active lasso / marquee preview
      if (isDrawingRef.current) {
        ctx.save();
        ctx.strokeStyle = selectionMode === "add" ? "#60a5fa" : "#fb7185";
        ctx.lineWidth = Math.max(1.5, 2 / zoom);
        ctx.setLineDash([6 / zoom, 4 / zoom]);

        if (activeTool === "lasso" && lassoPointsRef.current.length > 1) {
          ctx.beginPath();
          ctx.moveTo(lassoPointsRef.current[0].x, lassoPointsRef.current[0].y);
          for (let i = 1; i < lassoPointsRef.current.length; i++) {
            ctx.lineTo(lassoPointsRef.current[i].x, lassoPointsRef.current[i].y);
          }
          ctx.closePath();
          ctx.stroke();
        } else if (
          (activeTool === "rect" || activeTool === "ellipse") &&
          dragStartPtRef.current &&
          shapeCurrentPtRef.current
        ) {
          const a = dragStartPtRef.current;
          const b = shapeCurrentPtRef.current;
          const x = Math.min(a.x, b.x);
          const y = Math.min(a.y, b.y);
          const w = Math.abs(b.x - a.x);
          const h = Math.abs(b.y - a.y);

          ctx.beginPath();
          if (activeTool === "rect") {
            ctx.rect(x, y, w, h);
          } else {
            ctx.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2);
          }
          ctx.stroke();
        }
        ctx.restore();
      }
    }, [activeTool, compareMode, imgSize, layers, selectionMode, showMaskOverlay, splitRatio, zoom]);

    // Load base image
    useEffect(() => {
      if (!baseImageUrl) return;
      const img = new Image();
      img.onload = () => {
        baseImgRef.current = img;
        const dims = { width: img.naturalWidth, height: img.naturalHeight };
        setImgSize(dims);
        onImageLoaded(dims);

        const maskCanvas = document.createElement("canvas");
        maskCanvas.width = dims.width;
        maskCanvas.height = dims.height;
        maskCanvasRef.current = maskCanvas;
        historyRef.current = [];
        historyIndexRef.current = -1;

        const mctx = maskCanvas.getContext("2d", { willReadFrequently: true });
        if (mctx) {
          mctx.clearRect(0, 0, dims.width, dims.height);
          const snap = mctx.getImageData(0, 0, dims.width, dims.height);
          historyRef.current = [snap];
          historyIndexRef.current = 0;
        }
        notifyStats();
        fitToScreen(dims);
      };
      img.src = baseImageUrl;
    }, [baseImageUrl]);

    // Preload layer images when layers change
    useEffect(() => {
      let cancelled = false;
      const pending: Promise<void>[] = [];

      for (const layer of layers) {
        if (!layerImagesRef.current.has(layer.id)) {
          pending.push(
            new Promise((resolve) => {
              const im = new Image();
              im.onload = () => {
                if (!cancelled) {
                  layerImagesRef.current.set(layer.id, im);
                }
                resolve();
              };
              im.onerror = () => resolve();
              im.src = layer.imageUrl;
            })
          );
        }
      }
      if (pending.length > 0) {
        Promise.all(pending).then(() => {
          if (!cancelled) drawCanvas();
        });
      } else {
        drawCanvas();
      }
      return () => {
        cancelled = true;
      };
    }, [layers, drawCanvas]);

    useEffect(() => {
      drawCanvas();
    }, [drawCanvas]);

    // Spacebar pan shortcut
    useEffect(() => {
      const onKeyDown = (e: KeyboardEvent) => {
        if (e.code === "Space" && !isInputFocused(e.target)) {
          e.preventDefault();
          setSpacePressed(true);
        }
      };
      const onKeyUp = (e: KeyboardEvent) => {
        if (e.code === "Space") setSpacePressed(false);
      };
      window.addEventListener("keydown", onKeyDown);
      window.addEventListener("keyup", onKeyUp);
      return () => {
        window.removeEventListener("keydown", onKeyDown);
        window.removeEventListener("keyup", onKeyUp);
      };
    }, []);

    const buildCompositeCanvas = useCallback((): HTMLCanvasElement | null => {
      const baseImg = baseImgRef.current;
      if (!baseImg || !imgSize) return null;
      const out = document.createElement("canvas");
      out.width = imgSize.width;
      out.height = imgSize.height;
      const octx = out.getContext("2d");
      if (!octx) return null;
      octx.drawImage(baseImg, 0, 0, imgSize.width, imgSize.height);
      for (const layer of layers) {
        if (!layer.visible || layer.opacity <= 0) continue;
        const im = layerImagesRef.current.get(layer.id);
        if (im) {
          octx.globalAlpha = layer.opacity;
          octx.drawImage(im, 0, 0, imgSize.width, imgSize.height);
        }
      }
      octx.globalAlpha = 1;
      return out;
    }, [imgSize, layers]);

    useImperativeHandle(ref, () => ({
      exportMaskB64: () => {
        const maskCanvas = maskCanvasRef.current;
        if (!maskCanvas) return null;
        const out = document.createElement("canvas");
        out.width = maskCanvas.width;
        out.height = maskCanvas.height;
        const octx = out.getContext("2d");
        if (!octx) return null;
        octx.fillStyle = "#000000";
        octx.fillRect(0, 0, out.width, out.height);
        octx.drawImage(maskCanvas, 0, 0);
        return out.toDataURL("image/png");
      },
      exportCompositeImageB64: (format = "png") => {
        const out = buildCompositeCanvas();
        if (!out) return null;
        return out.toDataURL(`image/${format}`, 0.95);
      },
      exportSelectedCutout: () => {
        const maskCanvas = maskCanvasRef.current;
        const composite = buildCompositeCanvas();
        if (!maskCanvas || !composite) return null;
        const mctx = maskCanvas.getContext("2d", { willReadFrequently: true });
        if (!mctx) return null;
        const { width, height, data } = mctx.getImageData(
          0,
          0,
          maskCanvas.width,
          maskCanvas.height
        );
        let minX = width;
        let minY = height;
        let maxX = -1;
        let maxY = -1;
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) {
            const alpha = data[(y * width + x) * 4 + 3];
            if (alpha > 8) {
              if (x < minX) minX = x;
              if (y < minY) minY = y;
              if (x > maxX) maxX = x;
              if (y > maxY) maxY = y;
            }
          }
        }
        if (maxX < minX || maxY < minY) return null;

        const cropW = maxX - minX + 1;
        const cropH = maxY - minY + 1;
        const cutout = document.createElement("canvas");
        cutout.width = cropW;
        cutout.height = cropH;
        const cctx = cutout.getContext("2d");
        if (!cctx) return null;

        cctx.drawImage(composite, minX, minY, cropW, cropH, 0, 0, cropW, cropH);
        cctx.globalCompositeOperation = "destination-in";
        cctx.drawImage(maskCanvas, minX, minY, cropW, cropH, 0, 0, cropW, cropH);
        cctx.globalCompositeOperation = "source-over";

        return {
          dataUrl: cutout.toDataURL("image/png"),
          width: cropW,
          height: cropH,
        };
      },
      fillMaskFromStamp: (stamp: CopiedStamp, placement: StampPlacement) => {
        const maskCanvas = maskCanvasRef.current;
        if (!maskCanvas) return;
        const mctx = maskCanvas.getContext("2d");
        if (!mctx) return;
        const im = new Image();
        im.onload = () => {
          mctx.save();
          const cx = placement.x + placement.width / 2;
          const cy = placement.y + placement.height / 2;
          mctx.translate(cx, cy);
          mctx.rotate((placement.rotationDeg * Math.PI) / 180);
          mctx.drawImage(
            im,
            -placement.width / 2,
            -placement.height / 2,
            placement.width,
            placement.height
          );
          mctx.restore();
          pushHistory();
          drawCanvas();
        };
        im.src = stamp.dataUrl;
      },
      clearMask: () => {
        const maskCanvas = maskCanvasRef.current;
        if (!maskCanvas) return;
        const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) return;
        ctx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
        pushHistory();
        drawCanvas();
      },
      invertMask: () => {
        const maskCanvas = maskCanvasRef.current;
        if (!maskCanvas) return;
        const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) return;
        const imgData = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
        const d = imgData.data;
        for (let i = 0; i < d.length; i += 4) {
          const invAlpha = 255 - d[i + 3];
          d[i] = 255;
          d[i + 1] = 255;
          d[i + 2] = 255;
          d[i + 3] = invAlpha;
        }
        ctx.putImageData(imgData, 0, 0);
        pushHistory();
        drawCanvas();
      },
      undoMask: () => {
        const maskCanvas = maskCanvasRef.current;
        if (!maskCanvas || historyIndexRef.current <= 0) return;
        const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) return;
        historyIndexRef.current -= 1;
        ctx.putImageData(historyRef.current[historyIndexRef.current], 0, 0);
        notifyStats();
        drawCanvas();
      },
      redoMask: () => {
        const maskCanvas = maskCanvasRef.current;
        if (!maskCanvas || historyIndexRef.current >= historyRef.current.length - 1) return;
        const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) return;
        historyIndexRef.current += 1;
        ctx.putImageData(historyRef.current[historyIndexRef.current], 0, 0);
        notifyStats();
        drawCanvas();
      },
      fitToScreen: () => fitToScreen(),
    }));

    const clientToImagePoint = (clientX: number, clientY: number): Point | null => {
      const canvas = displayCanvasRef.current;
      if (!canvas || !imgSize) return null;
      const rect = canvas.getBoundingClientRect();
      const x = ((clientX - rect.left) / rect.width) * imgSize.width;
      const y = ((clientY - rect.top) / rect.height) * imgSize.height;
      return { x, y };
    };

    const stampBrushPoint = (ctx: CanvasRenderingContext2D, pt: Point, erase: boolean) => {
      const r = brushSize / 2;
      ctx.save();
      ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
      if (brushHardness >= 98) {
        ctx.fillStyle = "rgba(255,255,255,1)";
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
        ctx.fill();
      } else {
        const innerR = r * (brushHardness / 100) * 0.85;
        const grad = ctx.createRadialGradient(pt.x, pt.y, innerR, pt.x, pt.y, r);
        grad.addColorStop(0, "rgba(255,255,255,1)");
        grad.addColorStop(1, "rgba(255,255,255,0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    };

    const strokeSegment = (from: Point, to: Point, erase: boolean) => {
      const maskCanvas = maskCanvasRef.current;
      if (!maskCanvas) return;
      const ctx = maskCanvas.getContext("2d");
      if (!ctx) return;

      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const dist = Math.hypot(dx, dy);
      const step = Math.max(1.5, brushSize * 0.15);
      const count = Math.max(1, Math.ceil(dist / step));

      for (let i = 0; i <= count; i++) {
        const t = i / count;
        stampBrushPoint(ctx, { x: from.x + dx * t, y: from.y + dy * t }, erase);
      }
      drawCanvas();
    };

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!imgSize) return;
      e.currentTarget.setPointerCapture(e.pointerId);

      // Photoshop-style Alt + Right-Click + Drag (or Ctrl/Meta+Alt+Right-Click) to resize brush/eraser
      if (e.button === 2 && (e.altKey || e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        const pt = clientToImagePoint(e.clientX, e.clientY) || {
          x: imgSize.width / 2,
          y: imgSize.height / 2,
        };
        brushResizeRef.current = {
          startX: e.clientX,
          startY: e.clientY,
          startSize: brushSize,
          startHardness: brushHardness,
          anchorPt: pt,
        };
        setHoverPoint(pt);
        setIsResizingBrush(true);
        return;
      }

      if (e.button === 2) {
        return;
      }

      if (activeTool === "pan" || spacePressed || e.button === 1) {
        isPanningRef.current = true;
        panStartRef.current = { x: e.clientX, y: e.clientY };
        panOriginRef.current = { ...pan };
        return;
      }

      const pt = clientToImagePoint(e.clientX, e.clientY);
      if (!pt) return;

      isDrawingRef.current = true;
      lastPtRef.current = pt;
      dragStartPtRef.current = pt;
      shapeCurrentPtRef.current = pt;

      if (activeTool === "brush" || activeTool === "eraser") {
        strokeSegment(pt, pt, activeTool === "eraser");
      } else if (activeTool === "lasso") {
        lassoPointsRef.current = [pt];
        drawCanvas();
      }
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (brushResizeRef.current) {
        const resize = brushResizeRef.current;
        const dx = e.clientX - resize.startX;
        const dy = e.clientY - resize.startY;
        const sizeRate = Math.max(0.6, resize.startSize * 0.014);
        const nextSize = Math.max(1, Math.round(resize.startSize + dx * sizeRate));
        const nextHardness = Math.max(
          10,
          Math.min(100, Math.round(resize.startHardness - dy * 0.4))
        );
        onBrushSizeChange?.(nextSize);
        onBrushHardnessChange?.(nextHardness);
        setHoverPoint(resize.anchorPt);
        return;
      }

      const pt = clientToImagePoint(e.clientX, e.clientY);
      if (pt) setHoverPoint(pt);

      if (isPanningRef.current) {
        setPan({
          x: panOriginRef.current.x + (e.clientX - panStartRef.current.x),
          y: panOriginRef.current.y + (e.clientY - panStartRef.current.y),
        });
        return;
      }

      if (!isDrawingRef.current || !pt) return;

      if (activeTool === "brush" || activeTool === "eraser") {
        const prev = lastPtRef.current || pt;
        strokeSegment(prev, pt, activeTool === "eraser");
        lastPtRef.current = pt;
      } else if (activeTool === "lasso") {
        lassoPointsRef.current.push(pt);
        drawCanvas();
      } else if (activeTool === "rect" || activeTool === "ellipse") {
        shapeCurrentPtRef.current = pt;
        drawCanvas();
      }
    };

    const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }

      if (brushResizeRef.current) {
        brushResizeRef.current = null;
        setIsResizingBrush(false);
        return;
      }

      if (isPanningRef.current) {
        isPanningRef.current = false;
        return;
      }

      if (!isDrawingRef.current) return;
      isDrawingRef.current = false;

      const maskCanvas = maskCanvasRef.current;
      if (maskCanvas) {
        const mctx = maskCanvas.getContext("2d");
        if (mctx) {
          const erase = selectionMode === "subtract";
          mctx.save();
          mctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
          mctx.fillStyle = "rgba(255,255,255,1)";

          if (activeTool === "lasso" && lassoPointsRef.current.length > 2) {
            mctx.beginPath();
            mctx.moveTo(lassoPointsRef.current[0].x, lassoPointsRef.current[0].y);
            for (let i = 1; i < lassoPointsRef.current.length; i++) {
              mctx.lineTo(lassoPointsRef.current[i].x, lassoPointsRef.current[i].y);
            }
            mctx.closePath();
            mctx.fill();
          } else if (
            (activeTool === "rect" || activeTool === "ellipse") &&
            dragStartPtRef.current &&
            shapeCurrentPtRef.current
          ) {
            const a = dragStartPtRef.current;
            const b = shapeCurrentPtRef.current;
            const x = Math.min(a.x, b.x);
            const y = Math.min(a.y, b.y);
            const w = Math.abs(b.x - a.x);
            const h = Math.abs(b.y - a.y);
            if (w >= 2 && h >= 2) {
              mctx.beginPath();
              if (activeTool === "rect") {
                mctx.rect(x, y, w, h);
              } else {
                mctx.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2);
              }
              mctx.fill();
            }
          }
          mctx.restore();
        }
      }

      lassoPointsRef.current = [];
      dragStartPtRef.current = null;
      shapeCurrentPtRef.current = null;
      lastPtRef.current = null;
      pushHistory();
      drawCanvas();
    };

    const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.1 : -0.1;
      const next = Math.max(0.15, Math.min(4, Number((zoom + delta).toFixed(2))));
      onZoomChange(next);
    };

    const showBrushCursor =
      ((activeTool === "brush" || activeTool === "eraser") && !spacePressed && hoverPoint) ||
      (isResizingBrush && hoverPoint);

    return (
      <div
        ref={containerRef}
        onWheel={handleWheel}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          const f = e.dataTransfer.files?.[0];
          if (
            f &&
            (f.type.startsWith("image/") ||
              /\.(jpg|jpeg|png|webp|gif|bmp|svg|heic|heif|avif|tif|tiff)$/i.test(f.name))
          ) {
            onDropImageFile(f);
          }
        }}
        onPointerMove={(e) => {
          if (stampDragRef.current && onStampPlacementChange) {
            const drag = stampDragRef.current;
            const dx = (e.clientX - drag.startX) / zoom;
            const dy = (e.clientY - drag.startY) / zoom;
            if (drag.mode === "move") {
              onStampPlacementChange({
                ...drag.origin,
                x: Math.round(drag.origin.x + dx),
                y: Math.round(drag.origin.y + dy),
              });
            } else if (drag.mode === "rotate") {
              const curAngle =
                (Math.atan2(e.clientY - drag.centerScreenY, e.clientX - drag.centerScreenX) *
                  180) /
                Math.PI;
              let delta = curAngle - drag.startAngleDeg;
              while (delta > 180) delta -= 360;
              while (delta < -180) delta += 360;
              let nextRot = Math.round(drag.origin.rotationDeg + delta);
              while (nextRot > 180) nextRot -= 360;
              while (nextRot < -180) nextRot += 360;
              onStampPlacementChange({
                ...drag.origin,
                rotationDeg: nextRot,
              });
            } else {
              const aspect = drag.origin.width / Math.max(1, drag.origin.height);
              let nextX = drag.origin.x;
              let nextY = drag.origin.y;
              let nextW = drag.origin.width;
              let nextH = drag.origin.height;

              if (drag.mode === "resize-br") {
                nextW = Math.max(24, Math.round(drag.origin.width + dx));
                nextH = e.shiftKey
                  ? Math.max(24, Math.round(drag.origin.height + dy))
                  : Math.max(24, Math.round(nextW / aspect));
              } else if (drag.mode === "resize-tr") {
                nextW = Math.max(24, Math.round(drag.origin.width + dx));
                nextH = e.shiftKey
                  ? Math.max(24, Math.round(drag.origin.height - dy))
                  : Math.max(24, Math.round(nextW / aspect));
                nextY = Math.round(drag.origin.y + (drag.origin.height - nextH));
              } else if (drag.mode === "resize-bl") {
                nextW = Math.max(24, Math.round(drag.origin.width - dx));
                nextH = e.shiftKey
                  ? Math.max(24, Math.round(drag.origin.height + dy))
                  : Math.max(24, Math.round(nextW / aspect));
                nextX = Math.round(drag.origin.x + (drag.origin.width - nextW));
              } else if (drag.mode === "resize-tl") {
                nextW = Math.max(24, Math.round(drag.origin.width - dx));
                nextH = e.shiftKey
                  ? Math.max(24, Math.round(drag.origin.height - dy))
                  : Math.max(24, Math.round(nextW / aspect));
                nextX = Math.round(drag.origin.x + (drag.origin.width - nextW));
                nextY = Math.round(drag.origin.y + (drag.origin.height - nextH));
              }

              onStampPlacementChange({
                ...drag.origin,
                x: nextX,
                y: nextY,
                width: nextW,
                height: nextH,
              });
            }
            return;
          }
          if (isDraggingSplitRef.current && displayCanvasRef.current) {
            const rect = displayCanvasRef.current.getBoundingClientRect();
            const ratio = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width));
            setSplitRatio(ratio);
          }
        }}
        onPointerUp={() => {
          stampDragRef.current = null;
          isDraggingSplitRef.current = false;
        }}
        className="flex-1 checkerboard-bg relative overflow-hidden flex items-center justify-center"
      >
        {imgSize && (
          <div
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px)`,
              width: imgSize.width * zoom,
              height: imgSize.height * zoom,
            }}
            className="relative shadow-2xl shadow-black/70 ring-1 ring-white/10"
          >
            <canvas
              ref={displayCanvasRef}
              width={imgSize.width}
              height={imgSize.height}
              onContextMenu={(e) => {
                if (e.altKey || e.metaKey || e.ctrlKey || isResizingBrush) {
                  e.preventDefault();
                }
              }}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={() => {
                if (!brushResizeRef.current) setHoverPoint(null);
              }}
              style={{
                width: imgSize.width * zoom,
                height: imgSize.height * zoom,
                cursor:
                  isResizingBrush
                    ? "ew-resize"
                    : activeTool === "pan" || spacePressed
                      ? isPanningRef.current
                        ? "grabbing"
                        : "grab"
                      : showBrushCursor
                        ? "none"
                        : "crosshair",
              }}
              className="block touch-none"
            />

            {/* Crisp scaled brush cursor ring + live resize HUD */}
            {showBrushCursor && (
              <div
                style={{
                  left: hoverPoint.x * zoom,
                  top: hoverPoint.y * zoom,
                  width: brushSize * zoom,
                  height: brushSize * zoom,
                }}
                className={`pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 rounded-full border ${
                  activeTool === "eraser"
                    ? "border-amber-300/90 bg-amber-300/15"
                    : "border-white/90 bg-rose-500/20"
                } shadow-[0_0_0_1px_rgba(0,0,0,0.6)]`}
              >
                {isResizingBrush && (
                  <div className="absolute -top-7 left-1/2 -translate-x-1/2 px-2 py-0.5 rounded bg-slate-950/90 border border-blue-400/50 text-[10px] font-mono text-slate-100 whitespace-nowrap shadow">
                    Size {brushSize}px • Hard {brushHardness}%
                  </div>
                )}
              </div>
            )}

            {/* Interactive Source Stamp Placement Overlay */}
            {activeStamp && stampPlacement && !compareMode && (
              <div
                style={{
                  left: stampPlacement.x * zoom,
                  top: stampPlacement.y * zoom,
                  width: stampPlacement.width * zoom,
                  height: stampPlacement.height * zoom,
                  transform: `rotate(${stampPlacement.rotationDeg}deg)`,
                }}
                className="pointer-events-none absolute border-2 border-dashed border-fuchsia-400 shadow-[0_0_12px_rgba(217,70,239,0.45)] z-10"
              >
                <img
                  src={activeStamp.dataUrl}
                  alt="Copied Stamp"
                  style={{ opacity: stampPlacement.previewOpacity }}
                  className="w-full h-full object-fill select-none pointer-events-none"
                />

                {/* Top Lollipop Rotate Handle + Move Pill */}
                <div className="pointer-events-none absolute -top-11 left-1/2 -translate-x-1/2 flex flex-col items-center">
                  <button
                    type="button"
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      const canvasRect = displayCanvasRef.current?.getBoundingClientRect();
                      const cx =
                        (canvasRect?.left ?? 0) +
                        (stampPlacement.x + stampPlacement.width / 2) * zoom;
                      const cy =
                        (canvasRect?.top ?? 0) +
                        (stampPlacement.y + stampPlacement.height / 2) * zoom;
                      const startAngle =
                        (Math.atan2(e.clientY - cy, e.clientX - cx) * 180) / Math.PI;
                      stampDragRef.current = {
                        mode: "rotate",
                        startX: e.clientX,
                        startY: e.clientY,
                        centerScreenX: cx,
                        centerScreenY: cy,
                        startAngleDeg: startAngle,
                        origin: { ...stampPlacement },
                      };
                    }}
                    title="Left-click & drag to rotate stamp"
                    className="pointer-events-auto w-5 h-5 rounded-full bg-amber-400 hover:bg-amber-300 border border-slate-950 text-[10px] font-bold text-slate-950 flex items-center justify-center shadow cursor-grab active:cursor-grabbing"
                  >
                    ↻
                  </button>
                  <div className="w-0.5 h-2 bg-fuchsia-400" />
                  <button
                    type="button"
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      stampDragRef.current = {
                        mode: "move",
                        startX: e.clientX,
                        startY: e.clientY,
                        centerScreenX: 0,
                        centerScreenY: 0,
                        startAngleDeg: 0,
                        origin: { ...stampPlacement },
                      };
                    }}
                    title="Drag to move copied stamp (brush strokes still paint Target Mask around it)"
                    className="pointer-events-auto px-2 py-0.5 rounded bg-fuchsia-500 hover:bg-fuchsia-400 text-[10px] font-bold text-slate-950 shadow cursor-move whitespace-nowrap"
                  >
                    Move ({stampPlacement.rotationDeg}°)
                  </button>
                </div>

                {/* 4 Corner Handles: Left-Drag to Resize, Alt+Left-Drag to Rotate */}
                {(
                  [
                    {
                      mode: "resize-tl",
                      pos: "-top-2 -left-2 cursor-nwse-resize",
                    },
                    {
                      mode: "resize-tr",
                      pos: "-top-2 -right-2 cursor-nesw-resize",
                    },
                    {
                      mode: "resize-bl",
                      pos: "-bottom-2 -left-2 cursor-nesw-resize",
                    },
                    {
                      mode: "resize-br",
                      pos: "-bottom-2 -right-2 cursor-nwse-resize",
                    },
                  ] as const
                ).map((corner) => (
                  <div
                    key={corner.mode}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      const canvasRect = displayCanvasRef.current?.getBoundingClientRect();
                      const cx =
                        (canvasRect?.left ?? 0) +
                        (stampPlacement.x + stampPlacement.width / 2) * zoom;
                      const cy =
                        (canvasRect?.top ?? 0) +
                        (stampPlacement.y + stampPlacement.height / 2) * zoom;
                      const startAngle =
                        (Math.atan2(e.clientY - cy, e.clientX - cx) * 180) / Math.PI;
                      stampDragRef.current = {
                        mode: e.altKey ? "rotate" : corner.mode,
                        startX: e.clientX,
                        startY: e.clientY,
                        centerScreenX: cx,
                        centerScreenY: cy,
                        startAngleDeg: startAngle,
                        origin: { ...stampPlacement },
                      };
                    }}
                    title="Left-Drag to resize (Shift=free aspect, Alt+Drag=rotate)"
                    className={`pointer-events-auto absolute ${corner.pos} w-3.5 h-3.5 rounded-sm bg-fuchsia-400 hover:bg-white border border-slate-950 shadow`}
                  />
                ))}
              </div>
            )}

            {/* Before/After Split Comparison Handle */}
            {compareMode && layers.some((l) => l.visible) && (
              <div
                style={{ left: `${splitRatio * 100}%` }}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  isDraggingSplitRef.current = true;
                }}
                className="absolute inset-y-0 -translate-x-1/2 w-1 bg-violet-400 cursor-ew-resize z-20 shadow-[0_0_10px_rgba(139,92,246,0.85)]"
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 left-1/2 px-1.5 py-1 rounded bg-violet-600 text-[10px] font-bold text-white shadow whitespace-nowrap">
                  Before | After
                </div>
              </div>
            )}
          </div>
        )}

        {/* Helpful bottom-left hint bar */}
        <div className="pointer-events-none absolute bottom-3 left-3 px-2.5 py-1 rounded-md bg-black/60 backdrop-blur border border-white/10 text-[11px] text-slate-300">
          Drop image • Wheel: Zoom • Space+Drag: Pan • Alt+Right-Drag (or [ / ]): Brush Size • \: Mask
        </div>
      </div>
    );
  }
);

function isInputFocused(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName.toLowerCase();
  return tag === "input" || tag === "textarea" || tag === "select";
}
