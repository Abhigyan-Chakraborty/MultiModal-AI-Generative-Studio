import React, { useCallback, useEffect, useRef, useState } from "react";
import { CanvasWorkspace, CanvasWorkspaceHandle } from "./components/CanvasWorkspace";
import { LayerPanel } from "./components/LayerPanel";
import { PromptPanel, GanBlendRefineBadgeInfo } from "./components/PromptPanel";
import { SplashScreen } from "./components/SplashScreen";
import { ToolBar } from "./components/ToolBar";
import { TopBar } from "./components/TopBar";
import { VideoStoryboard } from "./components/VideoStoryboard";
import { VoiceStudio } from "./components/VoiceStudio";
import {
  AppTab,
  AutoPresetId,
  CopiedStamp,
  EditLayer,
  EnhancedPromptResult,
  GanRefineBlendResponse,
  HealthResponse,
  ParameterMode,
  SelectionMode,
  StampBlendAssistResponse,
  StampPlacement,
  ToolType,
  WorkspaceMode,
} from "./types";
import { createStarterSceneDataUrl } from "./utils/sampleImages";

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to decode image for stamp mask."));
    img.src = src;
  });
}

async function buildStampMaskB64(
  targetImageB64: string,
  stamp: CopiedStamp,
  placement: StampPlacement,
  paintedMaskB64?: string | null,
  clipToTargetMask = true
): Promise<string> {
  const targetImg = await loadHtmlImage(targetImageB64);
  const targetW = targetImg.naturalWidth || targetImg.width || 1;
  const targetH = targetImg.naturalHeight || targetImg.height || 1;

  const stampImg = await loadHtmlImage(stamp.dataUrl);
  const stampCanvas = document.createElement("canvas");
  stampCanvas.width = targetW;
  stampCanvas.height = targetH;
  const stampCtx = stampCanvas.getContext("2d");
  if (!stampCtx) {
    throw new Error("Could not create 2D context for stamp mask.");
  }

  stampCtx.save();
  stampCtx.translate(placement.x + placement.width / 2, placement.y + placement.height / 2);
  stampCtx.rotate((placement.rotationDeg * Math.PI) / 180);
  stampCtx.drawImage(
    stampImg,
    -placement.width / 2,
    -placement.height / 2,
    placement.width,
    placement.height
  );
  stampCtx.restore();

  const stampData = stampCtx.getImageData(0, 0, targetW, targetH).data;
  const pixelCount = targetW * targetH;
  const finalValues = new Uint8ClampedArray(pixelCount);

  if (paintedMaskB64) {
    const paintedImg = await loadHtmlImage(paintedMaskB64);
    const paintedCanvas = document.createElement("canvas");
    paintedCanvas.width = targetW;
    paintedCanvas.height = targetH;
    const paintedCtx = paintedCanvas.getContext("2d");
    if (paintedCtx) {
      paintedCtx.drawImage(paintedImg, 0, 0, targetW, targetH);
      const paintedData = paintedCtx.getImageData(0, 0, targetW, targetH).data;
      if (clipToTargetMask) {
        let hasIntersection = false;
        let hasStamp = false;
        for (let p = 0; p < pixelCount; p++) {
          const i = p * 4;
          const stampAlpha = stampData[i + 3];
          const lum = Math.round((paintedData[i] + paintedData[i + 1] + paintedData[i + 2]) / 3);
          const intersected = Math.min(stampAlpha, lum);
          finalValues[p] = intersected;
          if (intersected > 0) hasIntersection = true;
          if (stampAlpha > 0) hasStamp = true;
        }
        if (!hasIntersection) {
          for (let p = 0; p < pixelCount; p++) {
            const i = p * 4;
            finalValues[p] = hasStamp
              ? stampData[i + 3]
              : Math.round((paintedData[i] + paintedData[i + 1] + paintedData[i + 2]) / 3);
          }
        }
      } else {
        for (let p = 0; p < pixelCount; p++) {
          const i = p * 4;
          const stampAlpha = stampData[i + 3];
          const lum = Math.round((paintedData[i] + paintedData[i + 1] + paintedData[i + 2]) / 3);
          finalValues[p] = Math.max(stampAlpha, lum);
        }
      }
    } else {
      for (let p = 0; p < pixelCount; p++) {
        finalValues[p] = stampData[p * 4 + 3];
      }
    }
  } else {
    for (let p = 0; p < pixelCount; p++) {
      finalValues[p] = stampData[p * 4 + 3];
    }
  }

  const outCanvas = document.createElement("canvas");
  outCanvas.width = targetW;
  outCanvas.height = targetH;
  const outCtx = outCanvas.getContext("2d");
  if (!outCtx) {
    throw new Error("Could not create output 2D context for stamp mask.");
  }
  const outImgData = outCtx.createImageData(targetW, targetH);
  const outData = outImgData.data;
  for (let p = 0; p < pixelCount; p++) {
    const v = finalValues[p];
    const i = p * 4;
    outData[i] = v;
    outData[i + 1] = v;
    outData[i + 2] = v;
    outData[i + 3] = 255;
  }
  outCtx.putImageData(outImgData, 0, 0);
  return outCanvas.toDataURL("image/png");
}

export function App() {
  const canvasRef = useRef<CanvasWorkspaceHandle>(null);
  const activeRequestIdRef = useRef<string | null>(null);

  const [appTab, setAppTab] = useState<AppTab>("photo");
  const [attachedAudioUrl, setAttachedAudioUrl] = useState<string | null>(null);
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>("target");
  const [baseImageUrl, setBaseImageUrl] = useState<string>("");
  const [imageName, setImageName] = useState<string>("studio-sample.png");
  const [imageSize, setImageSize] = useState<{ width: number; height: number } | null>(null);

  const [sourceImageUrl, setSourceImageUrl] = useState<string>("");
  const [sourceImageName, setSourceImageName] = useState<string>("courtyard-sample.png");
  const [sourceImageSize, setSourceImageSize] = useState<{ width: number; height: number } | null>(
    null
  );

  const [stamps, setStamps] = useState<CopiedStamp[]>([]);
  const [activeStampId, setActiveStampId] = useState<string | null>(null);
  const [stampPlacement, setStampPlacement] = useState<StampPlacement | null>(null);
  const [clipToTargetMask, setClipToTargetMask] = useState(true);
  const [colorMatchStrength, setColorMatchStrength] = useState(0.65);
  const [ganBlendAssist, setGanBlendAssist] = useState(true);
  const [ganAssistStatus, setGanAssistStatus] = useState<string | null>(null);
  const [lastGanRefineInfo, setLastGanRefineInfo] = useState<GanBlendRefineBadgeInfo | null>(null);
  const [parameterMode, setParameterMode] = useState<ParameterMode>("auto");
  const [wholeImageMode, setWholeImageMode] = useState(false);

  const activeStamp = stamps.find((s) => s.id === activeStampId) || null;

  const [activeTool, setActiveTool] = useState<ToolType>("brush");
  const [selectionMode, setSelectionMode] = useState<SelectionMode>("add");
  const [showMaskOverlay, setShowMaskOverlay] = useState(true);
  const [compareMode, setCompareMode] = useState(false);
  const [zoom, setZoom] = useState(1);

  const [brushSize, setBrushSize] = useState(44);
  const [brushHardness, setBrushHardness] = useState(75);
  const [featherPx, setFeatherPx] = useState(12);
  const [paddingRatio, setPaddingRatio] = useState(0.35);

  const [maskCoveragePct, setMaskCoveragePct] = useState(0);
  const [canUndoMask, setCanUndoMask] = useState(false);
  const [canRedoMask, setCanRedoMask] = useState(false);

  const [rawPrompt, setRawPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState(
    "blurry, low quality, artifacts, deformed, cartoon, harsh seam, mismatched lighting"
  );
  const [autoEnhance, setAutoEnhance] = useState(true);
  const [strength, setStrength] = useState(0.85);
  const [guidanceScale, setGuidanceScale] = useState(7.5);
  const [steps, setSteps] = useState(28);
  const [seed, setSeed] = useState(-1);
  const [modelId, setModelId] = useState("Uminosachi/realisticVisionV51_v51VAE-inpainting");

  const [isEnhancing, setIsEnhancing] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [enhancedPreview, setEnhancedPreview] = useState<EnhancedPromptResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [layers, setLayers] = useState<EditLayer[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [showSplash, setShowSplash] = useState(true);

  useEffect(() => {
    if (!showSplash) return;
    const t = setTimeout(() => setShowSplash(false), 1800);
    return () => clearTimeout(t);
  }, [showSplash]);

  // Load starter samples on initial mount
  useEffect(() => {
    setBaseImageUrl(createStarterSceneDataUrl("studio"));
    setSourceImageUrl(createStarterSceneDataUrl("courtyard"));
  }, []);

  // Poll backend health every 10 seconds
  const fetchHealth = useCallback(async () => {
    try {
      const res = await fetch("/api/health");
      if (res.ok) {
        const data = (await res.json()) as HealthResponse;
        setHealth(data);
      }
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    fetchHealth();
    const timer = setInterval(fetchHealth, 10000);
    return () => clearInterval(timer);
  }, [fetchHealth]);

  // Global Photoshop-style keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inText =
        target &&
        ["input", "textarea", "select"].includes(target.tagName.toLowerCase());
      if (inText) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) canvasRef.current?.redoMask();
        else canvasRef.current?.undoMask();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        canvasRef.current?.redoMask();
        return;
      }

      switch (e.key.toLowerCase()) {
        case "b":
          setActiveTool("brush");
          break;
        case "e":
          setActiveTool("eraser");
          break;
        case "l":
          setActiveTool("lasso");
          break;
        case "m":
          setActiveTool("rect");
          break;
        case "o":
          setActiveTool("ellipse");
          break;
        case "h":
          setActiveTool("pan");
          break;
        case "\\":
          setShowMaskOverlay((v) => !v);
          break;
        case "[":
          setBrushSize((s) => Math.max(1, s - Math.max(4, Math.round(s * 0.12))));
          break;
        case "]":
          setBrushSize((s) => s + Math.max(4, Math.round(s * 0.12)));
          break;
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const applyLoadedImageUrl = (dataUrl: string, fileName: string) => {
    if (workspaceMode === "source") {
      setSourceImageUrl(dataUrl);
      setSourceImageName(fileName);
    } else {
      setBaseImageUrl(dataUrl);
      setImageName(fileName);
      setLayers([]);
      setStampPlacement(null);
    }
    setEnhancedPreview(null);
    setLastGanRefineInfo(null);
    setErrorMsg(null);
  };

  const decodeViaServer = async (rawDataUrl: string, fileName: string): Promise<string> => {
    const res = await fetch("/api/decode-image", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ imageB64: rawDataUrl, filename: fileName }),
    });
    const data = await res.json();
    if (!res.ok || !data.dataUrl) {
      throw new Error(data.error || `Could not decode image file: ${fileName}`);
    }
    return data.dataUrl as string;
  };

  const handleUploadFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = async () => {
      if (typeof reader.result !== "string") return;
      const rawUrl = reader.result;
      const extNeedsServer = /\.(heic|heif|avif|tif|tiff|bmp)$/i.test(file.name);

      if (extNeedsServer) {
        try {
          setErrorMsg(null);
          const pngUrl = await decodeViaServer(rawUrl, file.name);
          applyLoadedImageUrl(pngUrl, file.name);
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
        return;
      }

      // Test browser native decode first; fall back to backend decoder if browser rejects format
      const probe = new Image();
      probe.onload = () => applyLoadedImageUrl(rawUrl, file.name);
      probe.onerror = async () => {
        try {
          setErrorMsg(null);
          const pngUrl = await decodeViaServer(rawUrl, file.name);
          applyLoadedImageUrl(pngUrl, file.name);
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      };
      probe.src = rawUrl;
    };
    reader.readAsDataURL(file);
  };

  const handleLoadSample = (variant: "studio" | "courtyard") => {
    const url = createStarterSceneDataUrl(variant);
    if (workspaceMode === "source") {
      setSourceImageUrl(url);
      setSourceImageName(`${variant}-sample.png`);
    } else {
      setBaseImageUrl(url);
      setImageName(`${variant}-sample.png`);
      setLayers([]);
      setStampPlacement(null);
    }
    setEnhancedPreview(null);
    setLastGanRefineInfo(null);
    setErrorMsg(null);
  };

  const buildDefaultPlacement = (stamp: CopiedStamp): StampPlacement => {
    const tgtW = imageSize?.width || 960;
    const tgtH = imageSize?.height || 640;
    const maxW = tgtW * 0.45;
    const maxH = tgtH * 0.45;
    const scale = Math.min(1, maxW / stamp.width, maxH / stamp.height);
    const w = Math.max(32, Math.round(stamp.width * scale));
    const h = Math.max(32, Math.round(stamp.height * scale));
    return {
      x: Math.round((tgtW - w) / 2),
      y: Math.round((tgtH - h) / 2),
      width: w,
      height: h,
      rotationDeg: 0,
      previewOpacity: 0.92,
    };
  };

  const handleCopySourceRegion = () => {
    const cutout = canvasRef.current?.exportSelectedCutout();
    if (!cutout) {
      setErrorMsg("Paint or draw a selection on the source image first.");
      return;
    }
    const nextIndex = stamps.length + 1;
    const baseStem = sourceImageName.replace(/\.[^.]+$/, "");
    const stamp: CopiedStamp = {
      id: `stamp-${Date.now()}`,
      name: `Stamp ${nextIndex} (${baseStem})`,
      dataUrl: cutout.dataUrl,
      width: cutout.width,
      height: cutout.height,
      sourceName: sourceImageName,
    };
    setStamps((prev) => [...prev, stamp]);
    setActiveStampId(stamp.id);
    setStampPlacement(buildDefaultPlacement(stamp));
    setStrength(0.0);
    setColorMatchStrength(0.65);
    setEnhancedPreview(null);
    setErrorMsg(null);
    setWorkspaceMode("target");
  };

  const handleApplyManualPreset = (preset: AutoPresetId) => {
    setParameterMode("manual");
    if (preset === "exact_blend") {
      setStrength(0.0);
      setGuidanceScale(6.5);
      setSteps(24);
      setFeatherPx(18);
      setColorMatchStrength(0.65);
    } else if (preset === "natural_harmonize") {
      setStrength(0.22);
      setGuidanceScale(6.5);
      setSteps(24);
      setFeatherPx(16);
      setColorMatchStrength(0.55);
    } else {
      setStrength(0.82);
      setGuidanceScale(7.5);
      setSteps(28);
      setFeatherPx(12);
      setColorMatchStrength(0.45);
    }
  };

  const handlePreviewEnhance = async () => {
    if (!rawPrompt.trim()) return;
    setIsEnhancing(true);
    setErrorMsg(null);
    const isBlend = workspaceMode === "target" && Boolean(activeStamp && stampPlacement);
    const isWhole = !isBlend && (wholeImageMode || maskCoveragePct <= 0);
    try {
      const res =
        isBlend && ganBlendAssist
          ? await fetch("/api/stamp-blend-assist", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                prompt: rawPrompt.trim(),
                regionCoveragePct: maskCoveragePct,
                targetContext: imageName,
                stampContext: activeStamp?.name,
              }),
            })
          : await fetch("/api/enhance-prompt", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                prompt: rawPrompt,
                regionCoveragePct: isWhole ? 100 : maskCoveragePct,
                mode: isBlend ? "reference_blend" : isWhole ? "whole_edit" : "inpaint",
              }),
            });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prompt enhancement failed");
      const enhanced = data as StampBlendAssistResponse | EnhancedPromptResult;
      setEnhancedPreview(enhanced);
      if (parameterMode === "auto") {
        setNegativePrompt(enhanced.negativePrompt);
        setStrength(enhanced.recommendedStrength);
        setGuidanceScale(enhanced.recommendedGuidance);
        setSteps(enhanced.recommendedSteps);
        setFeatherPx(enhanced.recommendedFeatherPx);
        setColorMatchStrength(enhanced.recommendedColorMatch);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsEnhancing(false);
    }
  };

  const handleGenerate = async () => {
    if (!canvasRef.current || !rawPrompt.trim() || workspaceMode !== "target") return;
    const imageB64 = canvasRef.current.exportCompositeImageB64("png");
    const maskB64 = canvasRef.current.exportMaskB64();
    if (!imageB64) return;

    const isBlend = Boolean(activeStamp && stampPlacement);
    const isWhole = !isBlend && (wholeImageMode || maskCoveragePct <= 0);
    if (!isBlend && !isWhole && !maskB64) return;

    const reqId = `gen-${Date.now()}`;
    activeRequestIdRef.current = reqId;
    setIsGenerating(true);
    setErrorMsg(null);
    setGanAssistStatus(null);

    try {
      let assistResult: StampBlendAssistResponse | EnhancedPromptResult | null = enhancedPreview;
      let usedPrompt =
        autoEnhance && assistResult ? assistResult.positivePrompt : rawPrompt.trim();
      let usedNegative = negativePrompt;
      let usedStrength = strength;
      let usedGuidance = guidanceScale;
      let usedSteps = steps;
      let usedFeatherPx = featherPx;
      let usedColorMatch = colorMatchStrength;

      if (isBlend && ganBlendAssist) {
        if (!assistResult && (autoEnhance || parameterMode === "auto")) {
          setGanAssistStatus("Llama 3.2 tuning blend parameters...");
          const assistRes = await fetch("/api/stamp-blend-assist", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              targetImageB64: imageB64,
              sourceStampB64: activeStamp!.dataUrl,
              prompt: rawPrompt.trim(),
              regionCoveragePct: maskCoveragePct,
              targetContext: imageName,
              stampContext: activeStamp?.name,
            }),
          });
          const assistData = await assistRes.json();
          if (assistRes.ok) {
            assistResult = assistData as StampBlendAssistResponse;
            setEnhancedPreview(assistResult);
            if (autoEnhance) {
              usedPrompt = assistResult.positivePrompt;
            }
            if (parameterMode === "auto") {
              usedNegative = assistResult.negativePrompt;
              usedStrength = assistResult.recommendedStrength;
              usedGuidance = assistResult.recommendedGuidance;
              usedSteps = assistResult.recommendedSteps;
              usedFeatherPx = assistResult.recommendedFeatherPx;
              usedColorMatch = assistResult.recommendedColorMatch;
              setNegativePrompt(usedNegative);
              setStrength(usedStrength);
              setGuidanceScale(usedGuidance);
              setSteps(usedSteps);
              setFeatherPx(usedFeatherPx);
              setColorMatchStrength(usedColorMatch);
            }
          }
        }
        setGanAssistStatus("Synthesizing stamp & harmonizing lighting...");
      }

      const shouldAutoEnhance = isBlend && ganBlendAssist ? false : autoEnhance && !assistResult;
      // Avoid double-running Ollama parameter inference when preview already populated Auto values
      const effectiveParamMode =
        isBlend && ganBlendAssist
          ? "manual"
          : parameterMode === "auto" && assistResult
            ? "manual"
            : parameterMode;

      const endpoint = isBlend ? "/api/synthesize-blend" : "/api/inpaint";
      const payload = isBlend
        ? {
            targetImageB64: imageB64,
            sourceStampB64: activeStamp!.dataUrl,
            targetMaskB64: maskCoveragePct > 0 ? maskB64 : undefined,
            placement: stampPlacement,
            prompt: usedPrompt,
            negativePrompt: usedNegative,
            autoEnhance: shouldAutoEnhance,
            parameterMode: effectiveParamMode,
            strength: usedStrength,
            guidanceScale: usedGuidance,
            steps: usedSteps,
            seed,
            featherPx: usedFeatherPx,
            paddingRatio,
            clipToTargetMask,
            colorMatchStrength: usedColorMatch,
            modelId,
            regionCoveragePct: maskCoveragePct,
            requestId: reqId,
          }
        : {
            imageB64,
            maskB64: isWhole ? undefined : maskB64,
            wholeImage: isWhole,
            prompt: usedPrompt,
            negativePrompt: usedNegative,
            autoEnhance: shouldAutoEnhance,
            parameterMode: effectiveParamMode,
            strength: usedStrength,
            guidanceScale: usedGuidance,
            steps: usedSteps,
            seed,
            featherPx: usedFeatherPx,
            paddingRatio,
            modelId,
            regionCoveragePct: isWhole ? 100 : maskCoveragePct,
            requestId: reqId,
          };

      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || data.error || "Synthesis failed");
      }

      if (data.promptInfo) {
        const info = data.promptInfo as EnhancedPromptResult;
        assistResult = info;
        setEnhancedPreview(info);
        if (parameterMode === "auto") {
          setStrength(info.recommendedStrength);
          setGuidanceScale(info.recommendedGuidance);
          setSteps(info.recommendedSteps);
          setFeatherPx(info.recommendedFeatherPx);
          setColorMatchStrength(info.recommendedColorMatch);
        }
      }

      let finalResultB64: string = data.resultB64;
      let totalElapsedMs: number = Number(data.elapsedMs || 0);

      if (isBlend && ganBlendAssist) {
        setGanAssistStatus("Running GFPGAN face & LaMa edge refinement...");
        const refineMaskB64 = await buildStampMaskB64(
          imageB64,
          activeStamp!,
          stampPlacement!,
          maskCoveragePct > 0 ? maskB64 : null,
          clipToTargetMask
        );
        const ganRes = await fetch("/api/gan-refine-blend", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            targetImageB64: imageB64,
            blendedImageB64: data.resultB64,
            maskB64: refineMaskB64,
            featherPx: usedFeatherPx,
            runGfpgan: true,
            runLamaEdge: true,
            edgeBandPx: 6,
            colorMatchStrength:
              usedStrength <= 0.05
                ? 0
                : Math.min(0.12, Number((usedColorMatch * 0.15).toFixed(2))),
          }),
        });
        const ganData = (await ganRes.json()) as GanRefineBlendResponse & {
          error?: string;
          detail?: string;
        };
        if (!ganRes.ok) {
          throw new Error(ganData.detail || ganData.error || "GAN refine blend failed");
        }
        finalResultB64 = ganData.resultB64 || ganData.result_b64 || finalResultB64;
        totalElapsedMs += Number(ganData.elapsedMs || 0);
        setLastGanRefineInfo({
          facesDetected: ganData.facesDetected ?? 0,
          gfpganApplied: Boolean(ganData.gfpganApplied),
          lamaApplied: Boolean(ganData.lamaApplied),
          elapsedMs: totalElapsedMs,
          presetLabel: assistResult?.presetLabel,
          reasoning: assistResult?.reasoning,
          enhancedBy: assistResult?.enhancedBy,
        });
      }

      const newLayer: EditLayer = {
        id: `layer-${Date.now()}`,
        name: isBlend ? `Blend ${layers.length + 1}` : `Edit ${layers.length + 1}`,
        imageUrl: finalResultB64,
        rawPrompt: rawPrompt.trim(),
        usedPrompt: data.usedPrompt,
        negativePrompt: data.usedNegativePrompt,
        seed: data.seed,
        modelId: data.modelId,
        elapsedMs: totalElapsedMs,
        enhancedBy: data.promptInfo?.enhancedBy ?? (assistResult ? assistResult.enhancedBy : "direct"),
        opacity: 1,
        visible: true,
        cropBox: data.cropBox,
      };

      setLayers((prev) => [...prev, newLayer]);
      setShowMaskOverlay(false);
      if (isBlend) {
        setStampPlacement(null);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      activeRequestIdRef.current = null;
      setGanAssistStatus(null);
      setIsGenerating(false);
    }
  };

  const handleAbortGenerate = async () => {
    try {
      await fetch("/api/abort", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ requestId: activeRequestIdRef.current }),
      });
    } catch {
      // ignore
    }
  };

  const handleRunGanTool = async (tool: "lama" | "esrgan" | "gfpgan") => {
    if (!canvasRef.current || workspaceMode !== "target") return;
    const imageB64 = canvasRef.current.exportCompositeImageB64("png");
    if (!imageB64) return;
    const maskB64 = canvasRef.current.exportMaskB64();

    if (tool === "lama" && (!maskB64 || maskCoveragePct <= 0)) {
      setErrorMsg("Paint a mask over the object you want to erase first.");
      return;
    }

    setIsGenerating(true);
    setErrorMsg(null);
    try {
      const endpoint =
        tool === "lama"
          ? "/api/lama-erase"
          : tool === "esrgan"
            ? "/api/esrgan-upscale"
            : "/api/gfpgan-face";
      const body =
        tool === "lama"
          ? { imageB64, maskB64, expandPx: 4 }
          : tool === "esrgan"
            ? { imageB64, outscale: 2.0 }
            : { imageB64 };

      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "GAN tool failed");

      const resultUrl = data.result_b64 || data.resultB64;
      if (tool === "esrgan") {
        setBaseImageUrl(resultUrl);
        setLayers([]);
      } else {
        const label = tool === "lama" ? "LaMa Erase" : "GFPGAN Face";
        setLayers((prev) => [
          ...prev,
          {
            id: `layer-${Date.now()}`,
            name: `${label} ${prev.length + 1}`,
            imageUrl: resultUrl,
            rawPrompt: label,
            usedPrompt: label,
            negativePrompt: "",
            seed: 0,
            modelId: data.model_id || tool,
            elapsedMs: data.elapsed_ms || 0,
            enhancedBy: "direct",
            opacity: 1,
            visible: true,
            cropBox: [0, 0, imageSize?.width || 0, imageSize?.height || 0],
          },
        ]);
        if (tool === "lama") setShowMaskOverlay(false);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsGenerating(false);
    }
  };

  const handleExport = (format: "png" | "jpeg" | "webp") => {
    const dataUrl = canvasRef.current?.exportCompositeImageB64(format);
    if (!dataUrl) return;
    const link = document.createElement("a");
    const stem = imageName.replace(/\.[^.]+$/, "");
    link.download = `${stem}-edited.${format}`;
    link.href = dataUrl;
    link.click();
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#09070f] text-purple-50">
      {showSplash && <SplashScreen onDismiss={() => setShowSplash(false)} />}
      <TopBar
        appTab={appTab}
        onChangeAppTab={setAppTab}
        workspaceMode={workspaceMode}
        hasCopiedStamp={stamps.length > 0}
        imageName={workspaceMode === "source" ? sourceImageName : imageName}
        imageSize={workspaceMode === "source" ? sourceImageSize : imageSize}
        zoom={zoom}
        compareMode={compareMode}
        canUndoMask={canUndoMask}
        canRedoMask={canRedoMask}
        health={health}
        onOpenBrandScreen={() => setShowSplash(true)}
        onChangeWorkspaceMode={(mode) => {
          setWorkspaceMode(mode);
          setShowMaskOverlay(true);
          setErrorMsg(null);
        }}
        onUploadFile={handleUploadFile}
        onLoadSample={handleLoadSample}
        onZoomChange={setZoom}
        onFitScreen={() => canvasRef.current?.fitToScreen()}
        onToggleCompare={() => setCompareMode((v) => !v)}
        onUndoMask={() => canvasRef.current?.undoMask()}
        onRedoMask={() => canvasRef.current?.redoMask()}
        onExport={handleExport}
      />

      {appTab === "video" ? (
        <VideoStoryboard
          attachedAudioUrl={attachedAudioUrl}
          onClearAttachedAudio={() => setAttachedAudioUrl(null)}
        />
      ) : appTab === "voice" ? (
        <VoiceStudio
          onSendAudioToStoryboard={(audioUrl) => {
            setAttachedAudioUrl(audioUrl);
            setAppTab("video");
          }}
        />
      ) : (
      <div className="flex-1 flex min-h-0">
        <ToolBar
          activeTool={activeTool}
          selectionMode={selectionMode}
          showMaskOverlay={showMaskOverlay}
          onSelectTool={setActiveTool}
          onToggleSelectionMode={setSelectionMode}
          onToggleMaskOverlay={() => setShowMaskOverlay((v) => !v)}
          onInvertMask={() => canvasRef.current?.invertMask()}
          onClearMask={() => canvasRef.current?.clearMask()}
        />

        <CanvasWorkspace
          ref={canvasRef}
          baseImageUrl={workspaceMode === "source" ? sourceImageUrl : baseImageUrl}
          layers={workspaceMode === "source" ? [] : layers}
          activeTool={activeTool}
          selectionMode={selectionMode}
          brushSize={brushSize}
          brushHardness={brushHardness}
          showMaskOverlay={showMaskOverlay}
          compareMode={workspaceMode === "target" && compareMode}
          zoom={zoom}
          activeStamp={workspaceMode === "target" ? activeStamp : null}
          stampPlacement={workspaceMode === "target" ? stampPlacement : null}
          onStampPlacementChange={setStampPlacement}
          onBrushSizeChange={setBrushSize}
          onBrushHardnessChange={setBrushHardness}
          onZoomChange={setZoom}
          onImageLoaded={(dims) => {
            if (workspaceMode === "source") setSourceImageSize(dims);
            else setImageSize(dims);
          }}
          onMaskStatsChange={(pct, undo, redo) => {
            setMaskCoveragePct(pct);
            if (pct > 0 && maskCoveragePct === 0) {
              setWholeImageMode(false);
            }
            setCanUndoMask(undo);
            setCanRedoMask(redo);
          }}
          onDropImageFile={handleUploadFile}
        />

        <aside className="w-84 bg-[#110d1b] border-l border-[#291f42] violet-panel-glow p-3.5 overflow-y-auto flex flex-col justify-between gap-4 shrink-0">
          <PromptPanel
            workspaceMode={workspaceMode}
            activeTool={activeTool}
            imageSize={workspaceMode === "source" ? sourceImageSize : imageSize}
            brushSize={brushSize}
            brushHardness={brushHardness}
            featherPx={featherPx}
            paddingRatio={paddingRatio}
            rawPrompt={rawPrompt}
            negativePrompt={negativePrompt}
            autoEnhance={autoEnhance}
            parameterMode={parameterMode}
            wholeImageMode={wholeImageMode}
            strength={strength}
            guidanceScale={guidanceScale}
            steps={steps}
            seed={seed}
            modelId={modelId}
            maskCoveragePct={maskCoveragePct}
            isEnhancing={isEnhancing}
            isGenerating={isGenerating}
            enhancedPreview={enhancedPreview}
            errorMsg={errorMsg}
            stamps={stamps}
            activeStamp={activeStamp}
            stampPlacement={stampPlacement}
            clipToTargetMask={clipToTargetMask}
            colorMatchStrength={colorMatchStrength}
            ganBlendAssist={ganBlendAssist}
            ganAssistStatus={ganAssistStatus}
            lastGanRefineInfo={lastGanRefineInfo}
            onChangeBrushSize={setBrushSize}
            onChangeBrushHardness={setBrushHardness}
            onChangeFeatherPx={setFeatherPx}
            onChangePaddingRatio={setPaddingRatio}
            onChangeRawPrompt={(val) => {
              setRawPrompt(val);
              if (enhancedPreview) setEnhancedPreview(null);
            }}
            onChangeNegativePrompt={setNegativePrompt}
            onToggleAutoEnhance={setAutoEnhance}
            onChangeParameterMode={setParameterMode}
            onChangeWholeImageMode={(whole) => {
              setWholeImageMode(whole);
              setEnhancedPreview(null);
            }}
            onApplyManualPreset={handleApplyManualPreset}
            onChangeStrength={setStrength}
            onChangeGuidanceScale={setGuidanceScale}
            onChangeSteps={setSteps}
            onChangeSeed={setSeed}
            onChangeModelId={setModelId}
            onChangeStampPlacement={setStampPlacement}
            onToggleClipToTargetMask={setClipToTargetMask}
            onChangeColorMatchStrength={setColorMatchStrength}
            onToggleGanBlendAssist={(v) => {
              setGanBlendAssist(v);
              setEnhancedPreview(null);
            }}
            onCopySourceRegion={handleCopySourceRegion}
            onUseTargetAsSource={() => {
              setSourceImageUrl(baseImageUrl);
              setSourceImageName(imageName);
            }}
            onSelectAndPlaceStamp={(stampId) => {
              const found = stamps.find((s) => s.id === stampId);
              if (found) {
                setActiveStampId(found.id);
                setStampPlacement(buildDefaultPlacement(found));
                if (parameterMode === "auto") setStrength(0.0);
                setEnhancedPreview(null);
              }
            }}
            onRenameStamp={(stampId, newName) => {
              setStamps((prev) =>
                prev.map((s) => (s.id === stampId ? { ...s, name: newName } : s))
              );
            }}
            onDeleteStamp={(stampId) => {
              setStamps((prev) => prev.filter((s) => s.id !== stampId));
              if (activeStampId === stampId) {
                setActiveStampId(null);
                setStampPlacement(null);
                setEnhancedPreview(null);
              }
            }}
            onAutoMaskStampArea={() => {
              if (activeStamp && stampPlacement) {
                canvasRef.current?.fillMaskFromStamp(activeStamp, stampPlacement);
                setShowMaskOverlay(true);
              }
            }}
            onHideActiveStamp={() => {
              setStampPlacement(null);
              setEnhancedPreview(null);
            }}
            onPreviewEnhance={handlePreviewEnhance}
            onGenerate={handleGenerate}
            onAbortGenerate={handleAbortGenerate}
            onRunGanTool={handleRunGanTool}
          />

          <LayerPanel
            baseImageUrl={baseImageUrl}
            layers={layers}
            onToggleLayerVisibility={(id) =>
              setLayers((prev) =>
                prev.map((l) => (l.id === id ? { ...l, visible: !l.visible } : l))
              )
            }
            onChangeLayerOpacity={(id, opacity) =>
              setLayers((prev) =>
                prev.map((l) => (l.id === id ? { ...l, opacity } : l))
              )
            }
            onDeleteLayer={(id) =>
              setLayers((prev) => prev.filter((l) => l.id !== id))
            }
            onResetAllLayers={() => {
              setLayers([]);
              setLastGanRefineInfo(null);
            }}
          />
        </aside>
      </div>
      )}
    </div>
  );
}

export default App;
