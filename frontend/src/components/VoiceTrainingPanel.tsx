import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  FolderOpen,
  Info,
  Loader2,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Trash2,
  Volume2,
  X,
} from "lucide-react";
import {
  VoiceEvaluateResponse,
  VoiceProfile,
  VoiceProfileAudioResponse,
  VoiceTrainRequest,
  VoiceTrainResponse,
  VoiceTrainStatus,
} from "../types";
import { MicRecorder } from "./MicRecorder";

export interface VoiceTrainingPanelProps {
  profiles: VoiceProfile[];
  onProfilesChanged: () => Promise<void> | void;
  onError?: (msg: string | null) => void;
}

interface StoredSanityState {
  accepted: boolean;
  iteration: number;
  learningRate: number;
  lastEvaluation: VoiceEvaluateResponse | null;
}

const DEFAULT_EPOCHS = 10;
const DEFAULT_LR = 0.0005;
const MAX_SANITY_ITERATIONS = 5;
const DEFAULT_TEST_PHRASE =
  "Hello! This is a voice similarity sanity test for Nay's Imaginations studio.";
const SESSION_KEY_PREFIX = "nays_voice_sanity_v1:";

function readStoredSanity(profileId: string): StoredSanityState | null {
  try {
    const raw = window.sessionStorage.getItem(`${SESSION_KEY_PREFIX}${profileId}`);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredSanityState>;
    const evalMeta = parsed.lastEvaluation
      ? {
          ...parsed.lastEvaluation,
          original_audio_b64: "",
          synthesized_audio_b64: "",
        }
      : null;
    return {
      accepted: Boolean(parsed.accepted),
      iteration: typeof parsed.iteration === "number" && parsed.iteration >= 1 ? parsed.iteration : 1,
      learningRate:
        typeof parsed.learningRate === "number" && parsed.learningRate > 0
          ? parsed.learningRate
          : DEFAULT_LR,
      lastEvaluation: evalMeta,
    };
  } catch {
    return null;
  }
}

function writeStoredSanity(profileId: string, state: StoredSanityState): void {
  try {
    const sanitizedEval: VoiceEvaluateResponse | null = state.lastEvaluation
      ? {
          ...state.lastEvaluation,
          original_audio_b64: "",
          synthesized_audio_b64: "",
        }
      : null;
    window.sessionStorage.setItem(
      `${SESSION_KEY_PREFIX}${profileId}`,
      JSON.stringify({
        accepted: state.accepted,
        iteration: state.iteration,
        learningRate: state.learningRate,
        lastEvaluation: sanitizedEval,
      })
    );
  } catch {
    // ignore storage quota errors
  }
}

function clearStoredSanity(profileId: string): void {
  try {
    window.sessionStorage.removeItem(`${SESSION_KEY_PREFIX}${profileId}`);
  } catch {
    // ignore
  }
}

interface ExtraSampleItem {
  id: string;
  name: string;
  dataUrl: string;
}

export const VoiceTrainingPanel: React.FC<VoiceTrainingPanelProps> = ({
  profiles,
  onProfilesChanged,
  onError,
}) => {
  const [selectedProfileId, setSelectedProfileId] = useState<string>(profiles[0]?.id ?? "");
  const [epochs, setEpochs] = useState<number>(DEFAULT_EPOCHS);
  const [learningRate, setLearningRate] = useState<number>(DEFAULT_LR);
  const [trainStatus, setTrainStatus] = useState<VoiceTrainStatus | null>(null);
  const [evalResult, setEvalResult] = useState<VoiceEvaluateResponse | null>(null);
  const [originalAudio, setOriginalAudio] = useState<VoiceProfileAudioResponse | null>(null);
  const [testText, setTestText] = useState<string>(DEFAULT_TEST_PHRASE);
  const [iteration, setIteration] = useState<number>(1);
  const [accepted, setAccepted] = useState<boolean>(false);
  const [hydratedProfileId, setHydratedProfileId] = useState<string>("");

  const [isStartingTrain, setIsStartingTrain] = useState(false);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [isPlayingAB, setIsPlayingAB] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  // Model management states
  const [isRenaming, setIsRenaming] = useState(false);
  const [renameDraft, setRenameDraft] = useState("");
  const [isSavingRename, setIsSavingRename] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isCreatingQuickProfile, setIsCreatingQuickProfile] = useState(false);

  // Redo adversarial drawer
  const [redoOpen, setRedoOpen] = useState(false);
  const [extraSamples, setExtraSamples] = useState<ExtraSampleItem[]>([]);

  // Multi-file / folder voice model creation & Llama 3.2 dataset prompt
  const [showCreateBox, setShowCreateBox] = useState(false);
  const [newProfileName, setNewProfileName] = useState("");
  const [stagedFiles, setStagedFiles] = useState<ExtraSampleItem[]>([]);
  const [datasetDescription, setDatasetDescription] = useState("");
  const [isEnhancingDataset, setIsEnhancingDataset] = useState(false);
  const [datasetEnhancement, setDatasetEnhancement] = useState<{
    summary: string;
    recommendedEpochs: number;
    recommendedLr: number;
    speakerCharacteristics: string;
    notes: string;
    enhancedBy: string;
    warning?: string;
  } | null>(null);
  const [qualityGuide, setQualityGuide] = useState<{
    quality_score: number;
    grade: string;
    sample_rate: number;
    duration_sec: number;
    active_speech_sec: number;
    silence_pct: number;
    estimated_snr_db: number;
    peak_level: number;
    clipped_pct: number;
    recommended_epochs: number;
    recommended_lr: number;
    tips: string[];
  } | null>(null);
  const [isLoadingGuide, setIsLoadingGuide] = useState(false);

  const pollTimerRef = useRef<number | null>(null);
  const activeProfileRef = useRef<string>(selectedProfileId);
  const hydratedProfileIdRef = useRef<string>("");
  const testTextRef = useRef<string>(testText);
  const onErrorRef = useRef(onError);
  const isMountedRef = useRef<boolean>(true);
  const audioARef = useRef<HTMLAudioElement | null>(null);
  const audioBRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    onErrorRef.current = onError;
  }, [onError]);

  useEffect(() => {
    testTextRef.current = testText;
  }, [testText]);

  const selectedProfile = useMemo(
    () => profiles.find((p) => p.id === selectedProfileId) ?? null,
    [profiles, selectedProfileId]
  );

  const reportError = useCallback((msg: string | null) => {
    setLocalError(msg);
    onErrorRef.current?.(msg);
  }, []);

  const fetchQualityGuide = useCallback(async (profileId: string) => {
    if (!profileId) {
      setQualityGuide(null);
      return;
    }
    setIsLoadingGuide(true);
    try {
      const res = await fetch(`/api/voice-profiles/${encodeURIComponent(profileId)}/quality-guide`);
      if (res.ok) {
        const data = await res.json();
        if (activeProfileRef.current === profileId) {
          setQualityGuide(data);
        }
      }
    } catch {
      // non-fatal diagnostic
    } finally {
      if (isMountedRef.current) {
        setIsLoadingGuide(false);
      }
    }
  }, []);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      stopPolling();
    };
  }, [stopPolling]);

  // Keep selectedProfileId synced with profiles list
  useEffect(() => {
    if (profiles.length === 0) {
      setSelectedProfileId("");
      return;
    }
    if (!selectedProfileId || !profiles.some((p) => p.id === selectedProfileId)) {
      setSelectedProfileId(profiles[0].id);
    }
  }, [profiles, selectedProfileId]);

  const runEvaluation = useCallback(
    async (pid: string, iterNum: number) => {
      if (!pid) return;
      setIsEvaluating(true);
      reportError(null);
      try {
        const res = await fetch("/api/voice-evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            profileId: pid,
            testText: testTextRef.current.trim() || DEFAULT_TEST_PHRASE,
            iteration: iterNum,
          }),
        });
        const data = (await res.json()) as VoiceEvaluateResponse & { error?: string };
        if (!res.ok) {
          throw new Error(data.error || "Voice similarity evaluation failed.");
        }
        if (!isMountedRef.current || activeProfileRef.current !== pid) return;
        setEvalResult(data);
        setTrainStatus((prev) =>
          prev ? { ...prev, similarity_score: data.similarity_score } : prev
        );
      } catch (err) {
        if (!isMountedRef.current || activeProfileRef.current !== pid) return;
        reportError(err instanceof Error ? err.message : String(err));
      } finally {
        if (isMountedRef.current && activeProfileRef.current === pid) {
          setIsEvaluating(false);
        }
      }
    },
    [reportError]
  );

  const startPollingStatus = useCallback(
    (pid: string, iterForAutoEval: number) => {
      stopPolling();
      let prevStatus: string = "training";

      const pollOnce = async () => {
        if (!isMountedRef.current || activeProfileRef.current !== pid) {
          stopPolling();
          return;
        }
        try {
          const res = await fetch(`/api/voice-train-status/${encodeURIComponent(pid)}`);
          if (!res.ok) return;
          const st = (await res.json()) as VoiceTrainStatus;
          if (!isMountedRef.current || activeProfileRef.current !== pid) return;

          setTrainStatus(st);
          if (st.total_epochs > 0) setEpochs(st.total_epochs);

          if (st.status === "done") {
            stopPolling();
            if (prevStatus === "training") {
              prevStatus = "done";
              await runEvaluation(pid, iterForAutoEval);
            }
          } else if (st.status === "error") {
            stopPolling();
            reportError(st.error || "Voice training failed.");
          } else {
            prevStatus = st.status;
          }
        } catch {
          // transient polling glitch; next tick recovers
        }
      };

      void pollOnce();
      pollTimerRef.current = window.setInterval(() => {
        void pollOnce();
      }, 400);
    },
    [reportError, runEvaluation, stopPolling]
  );

  // Hydrate status, original audio, and sessionStorage when profile changes
  useEffect(() => {
    activeProfileRef.current = selectedProfileId;
    hydratedProfileIdRef.current = "";
    stopPolling();
    setConfirmDelete(false);
    setIsRenaming(false);
    setRedoOpen(false);
    setExtraSamples([]);
    setIsPlayingAB(false);
    setLocalError(null);
    void fetchQualityGuide(selectedProfileId);

    if (!selectedProfileId) {
      setTrainStatus(null);
      setEvalResult(null);
      setOriginalAudio(null);
      setAccepted(false);
      setIteration(1);
      setLearningRate(DEFAULT_LR);
      setHydratedProfileId("");
      return;
    }

    const stored = readStoredSanity(selectedProfileId);
    setAccepted(stored?.accepted ?? false);
    setIteration(stored?.iteration ?? 1);
    setLearningRate(stored?.learningRate ?? DEFAULT_LR);
    setEvalResult(stored?.lastEvaluation ?? null);
    setHydratedProfileId(selectedProfileId);
    hydratedProfileIdRef.current = selectedProfileId;

    const controller = new AbortController();

    const hydrate = async () => {
      try {
        const [stRes, audRes] = await Promise.all([
          fetch(`/api/voice-train-status/${encodeURIComponent(selectedProfileId)}`, {
            signal: controller.signal,
          }),
          fetch(`/api/voice-profiles/${encodeURIComponent(selectedProfileId)}/audio`, {
            signal: controller.signal,
          }),
        ]);

        if (!isMountedRef.current || activeProfileRef.current !== selectedProfileId) return;

        if (stRes.ok) {
          const st = (await stRes.json()) as VoiceTrainStatus;
          setTrainStatus(st);
          if (st.learning_rate > 0 && !stored) {
            setLearningRate(st.learning_rate);
          }
          if (st.status === "training") {
            startPollingStatus(selectedProfileId, stored?.iteration ?? 1);
          }
        } else {
          setTrainStatus(null);
        }

        if (audRes.ok) {
          const aud = (await audRes.json()) as VoiceProfileAudioResponse;
          setOriginalAudio(aud);
        } else {
          setOriginalAudio(null);
        }
      } catch {
        // ignore abort or offline errors
      }
    };

    void hydrate();

    return () => {
      hydratedProfileIdRef.current = "";
      controller.abort();
      stopPolling();
    };
  }, [selectedProfileId, startPollingStatus, stopPolling]);

  // Persist sanity loop metadata to sessionStorage only after active profile state has committed
  useEffect(() => {
    if (
      !selectedProfileId ||
      hydratedProfileId !== selectedProfileId ||
      hydratedProfileIdRef.current !== selectedProfileId
    ) {
      return;
    }
    writeStoredSanity(selectedProfileId, {
      accepted,
      iteration,
      learningRate,
      lastEvaluation: evalResult,
    });
  }, [accepted, evalResult, hydratedProfileId, iteration, learningRate, selectedProfileId]);

  const startTraining = async (opts?: {
    overrideLr?: number;
    samples?: string[];
    nextIteration?: number;
  }) => {
    if (!selectedProfileId) return;
    const targetLr = opts?.overrideLr ?? learningRate;
    const targetIter = opts?.nextIteration ?? iteration;
    const samplePayload = opts?.samples && opts.samples.length > 0 ? opts.samples : undefined;

    setIsStartingTrain(true);
    setAccepted(false);
    reportError(null);

    try {
      const reqBody: VoiceTrainRequest = {
        profileId: selectedProfileId,
        epochs,
        learningRate: targetLr,
        additionalSamplesB64: samplePayload,
        ...(datasetDescription.trim() ? { datasetDescription: datasetDescription.trim() } : {}),
      };
      const res = await fetch("/api/voice-train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      const data = (await res.json()) as VoiceTrainResponse & { error?: string };
      if (!res.ok) {
        throw new Error(data.error || "Failed to start voice training.");
      }

      if (!isMountedRef.current || activeProfileRef.current !== selectedProfileId) return;
      setLearningRate(data.learning_rate ?? targetLr);
      if (opts?.nextIteration !== undefined) {
        setIteration(opts.nextIteration);
      }
      setRedoOpen(false);
      setExtraSamples([]);

      if (data.status === "done") {
        // Fetch completed telemetry then evaluate
        const stRes = await fetch(
          `/api/voice-train-status/${encodeURIComponent(selectedProfileId)}`
        );
        if (stRes.ok) {
          setTrainStatus((await stRes.json()) as VoiceTrainStatus);
        }
        await runEvaluation(selectedProfileId, targetIter);
      } else {
        setTrainStatus({
          profile_id: selectedProfileId,
          status: "training",
          current_epoch: 0,
          total_epochs: epochs,
          loss_history: [],
          best_loss: 0,
          learning_rate: data.learning_rate ?? targetLr,
        });
        startPollingStatus(selectedProfileId, targetIter);
      }
    } catch (err) {
      reportError(err instanceof Error ? err.message : String(err));
    } finally {
      if (isMountedRef.current) {
        setIsStartingTrain(false);
      }
    }
  };

  const handleRenameSubmit = async () => {
    if (!selectedProfile || !renameDraft.trim()) return;
    setIsSavingRename(true);
    reportError(null);
    try {
      const res = await fetch(`/api/voice-profiles/${encodeURIComponent(selectedProfile.id)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: renameDraft.trim() }),
      });
      if (!res.ok) {
        const errData = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(errData.error || "Failed to rename voice profile.");
      }
      setIsRenaming(false);
      await onProfilesChanged();
    } catch (err) {
      reportError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsSavingRename(false);
    }
  };

  const handleDeleteProfile = async () => {
    if (!selectedProfile) return;
    const deletedId = selectedProfile.id;
    setIsDeleting(true);
    reportError(null);
    try {
      const res = await fetch(`/api/voice-profiles/${encodeURIComponent(deletedId)}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        const errData = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(errData.error || "Failed to delete voice profile.");
      }
      clearStoredSanity(deletedId);
      setConfirmDelete(false);
      await onProfilesChanged();
    } catch (err) {
      reportError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsDeleting(false);
    }
  };

  const handleApproveModel = async () => {
    if (!selectedProfileId) return;
    reportError(null);
    try {
      const res = await fetch(`/api/voice-profiles/${encodeURIComponent(selectedProfileId)}/approve`, {
        method: "POST",
      });
      const data = (await res.json()) as { approved?: boolean; error?: string };
      if (!res.ok) {
        throw new Error(data.error || "Failed to approve voice model.");
      }
      setAccepted(true);
      setRedoOpen(false);
      await onProfilesChanged();
    } catch (err) {
      reportError(err instanceof Error ? err.message : "Failed to approve voice model.");
    }
  };

  const handlePruneCrappyModels = async () => {
    reportError(null);
    try {
      const res = await fetch("/api/voice-profiles/prune", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ min_similarity: 0.72, delete_unapproved: false }),
      });
      const data = (await res.json()) as { pruned_count?: number; error?: string };
      if (!res.ok) {
        throw new Error(data.error || "Failed to prune models.");
      }
      await onProfilesChanged();
    } catch (err) {
      reportError(err instanceof Error ? err.message : "Failed to prune models.");
    }
  };

  const handleCreateQuickProfile = async (
    wavDataUrl: string,
    suggestedName: string,
    additionalAudioB64List?: string[]
  ) => {
    setIsCreatingQuickProfile(true);
    reportError(null);
    try {
      const res = await fetch("/api/voice-profiles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: suggestedName,
          audioB64: wavDataUrl,
          ...(additionalAudioB64List && additionalAudioB64List.length > 0
            ? { additionalAudioB64List }
            : {}),
        }),
      });
      const data = (await res.json()) as { profile?: VoiceProfile; error?: string };
      if (!res.ok) {
        throw new Error(data.error || "Failed to save voice profile.");
      }
      await onProfilesChanged();
      if (data.profile?.id) {
        setSelectedProfileId(data.profile.id);
      }
      setStagedFiles([]);
      setNewProfileName("");
      setShowCreateBox(false);
    } catch (err) {
      reportError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsCreatingQuickProfile(false);
    }
  };

  const handleStageMultipleFiles = (
    files: Array<{ wavDataUrl: string; suggestedName: string }>
  ) => {
    if (files.length === 0) return;
    setStagedFiles((prev) => [
      ...prev,
      ...files.map((f, idx) => ({
        id: `staged-${Date.now()}-${prev.length + idx}`,
        name: f.suggestedName,
        dataUrl: f.wavDataUrl,
      })),
    ]);
    if (!newProfileName.trim()) {
      setNewProfileName(files[0].suggestedName);
    }
  };

  const handleCreateFromStaged = async () => {
    if (stagedFiles.length === 0) return;
    const primary = stagedFiles[0];
    const extras = stagedFiles.slice(1).map((f) => f.dataUrl);
    const finalName = newProfileName.trim() || primary.name || "Custom Voice";
    await handleCreateQuickProfile(primary.dataUrl, finalName, extras);
  };

  const handleEnhanceDatasetPrompt = async () => {
    if (!datasetDescription.trim()) return;
    setIsEnhancingDataset(true);
    reportError(null);
    try {
      const res = await fetch("/api/enhance-voice-dataset-prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          description: datasetDescription.trim(),
          filesMeta: stagedFiles.map((f) => ({ name: f.name })),
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Failed to enhance dataset prompt.");
      }
      setDatasetEnhancement(data);
    } catch (err) {
      reportError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsEnhancingDataset(false);
    }
  };

  const handlePlayABSequence = async () => {
    const aEl = audioARef.current;
    const bEl = audioBRef.current;
    if (!aEl || !bEl) return;
    try {
      aEl.pause();
      bEl.pause();
      aEl.currentTime = 0;
      bEl.currentTime = 0;
      setIsPlayingAB(true);

      aEl.onended = () => {
        bEl.currentTime = 0;
        bEl.play().catch(() => setIsPlayingAB(false));
      };
      bEl.onended = () => {
        setIsPlayingAB(false);
      };
      await aEl.play();
    } catch {
      setIsPlayingAB(false);
    }
  };

  const adjustedRedoLr = useMemo(
    () => Math.max(0.00001, Number((learningRate * 0.6).toFixed(6))),
    [learningRate]
  );

  const isTraining = trainStatus?.status === "training" || isStartingTrain;
  const lossHistory = trainStatus?.loss_history ?? [];

  // SVG Loss Curve geometry
  const svgChart = useMemo(() => {
    const width = 420;
    const height = 130;
    const padL = 42;
    const padR = 14;
    const padT = 14;
    const padB = 22;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    if (lossHistory.length === 0) {
      return { width, height, padL, padR, padT, padB, plotW, plotH, points: [], minL: 0, maxL: 1 };
    }

    const minRaw = Math.min(...lossHistory);
    const maxRaw = Math.max(...lossHistory);
    const span = Math.max(0.01, maxRaw - minRaw);
    const minL = Math.max(0, minRaw - span * 0.1);
    const maxL = maxRaw + span * 0.1;

    const points = lossHistory.map((val, idx) => {
      const x =
        lossHistory.length === 1
          ? padL + plotW / 2
          : padL + (idx / (lossHistory.length - 1)) * plotW;
      const normY = (val - minL) / Math.max(1e-6, maxL - minL);
      const y = padT + (1 - normY) * plotH;
      return { x, y, val, epoch: idx + 1 };
    });

    const polyline = points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const areaPath =
      points.length > 0
        ? `M ${points[0].x.toFixed(1)},${(padT + plotH).toFixed(1)} ` +
          points.map((p) => `L ${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ") +
          ` L ${points[points.length - 1].x.toFixed(1)},${(padT + plotH).toFixed(1)} Z`
        : "";

    return { width, height, padL, padR, padT, padB, plotW, plotH, points, polyline, areaPath, minL, maxL };
  }, [lossHistory]);

  const statusBadge = useMemo(() => {
    if (accepted) {
      return {
        label: "Accepted",
        cls: "bg-emerald-500/15 border-emerald-500/40 text-emerald-200",
      };
    }
    if (isTraining) {
      return {
        label: "Training",
        cls: "bg-fuchsia-500/20 border-fuchsia-400/50 text-fuchsia-200 animate-pulse",
      };
    }
    if (evalResult || trainStatus?.status === "done") {
      return {
        label: evalResult ? "Evaluated" : "Trained",
        cls: "bg-violet-500/20 border-violet-400/45 text-violet-200",
      };
    }
    if (trainStatus?.status === "error") {
      return {
        label: "Error",
        cls: "bg-rose-500/20 border-rose-500/45 text-rose-200",
      };
    }
    return {
      label: "Untrained",
      cls: "bg-[#0d0a16] border-[#2a2042] text-purple-300/80",
    };
  }, [accepted, evalResult, isTraining, trainStatus?.status]);

  const tierStyle = useMemo(() => {
    if (!evalResult) return "";
    if (evalResult.tier === "excellent") {
      return "bg-emerald-500/15 border-emerald-500/45 text-emerald-200";
    }
    if (evalResult.tier === "good") {
      return "bg-amber-500/15 border-amber-500/45 text-amber-200";
    }
    return "bg-rose-500/15 border-rose-500/45 text-rose-200";
  }, [evalResult]);

  if (profiles.length === 0) {
    return (
      <div className="p-5 rounded-xl bg-[#110d1b] border border-[#291f42] text-purple-50 space-y-4 violet-panel-glow">
        <div className="flex items-center gap-2">
          <Sliders className="w-4 h-4 text-violet-400" />
          <h3 className="text-sm font-semibold text-purple-100">
            XTTS v2 Voice Model Training & Adversarial Sanity Test
          </h3>
        </div>
        <div className="p-4 rounded-lg bg-[#0d0a16] border border-[#2a2042] space-y-3">
          <p className="text-xs text-purple-200/85">
            No cloned voice profiles found yet. Record a sample or drag &amp; drop any audio files or folders (WAV, MP3, M4A, AAC, OGG, FLAC, OPUS, WEBM — any size) to create your first voice model.
          </p>
          <MicRecorder
            onAudioReady={(wav, name) => void handleCreateQuickProfile(wav, name)}
            onMultipleAudioReady={(files) => {
              if (files.length === 0) return;
              void handleCreateQuickProfile(
                files[0].wavDataUrl,
                files[0].suggestedName,
                files.slice(1).map((f) => f.wavDataUrl)
              );
            }}
            disabled={isCreatingQuickProfile}
            recordLabel="Record Voice Sample"
            uploadLabel="Upload Audio / Drop Folder"
          />
          {isCreatingQuickProfile && (
            <p className="text-[11px] text-violet-300 flex items-center gap-1.5">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Saving voice profile...
            </p>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="p-4 rounded-xl bg-[#110d1b] border border-[#291f42] text-purple-50 space-y-4 violet-panel-glow">
      {/* Header & Model Management Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#251b3b]">
        <div>
          <h3 className="text-sm font-semibold text-purple-100 flex items-center gap-2">
            <Sliders className="w-4 h-4 text-violet-400" />
            XTTS v2 Voice Model Training & Adversarial Sanity Test
          </h3>
          <p className="text-[11px] text-purple-300/70">
            Optimize speaker conditioning embeddings, monitor loss convergence, and verify voice fidelity via A/B adversarial testing.
          </p>
        </div>

        <span className={`px-2.5 py-1 rounded-full border text-[11px] font-medium ${statusBadge.cls}`}>
          {statusBadge.label}
        </span>
      </div>

      {/* Profile Selector & CRUD Management */}
      <div className="p-3 rounded-lg bg-[#0d0a16] border border-[#2a2042] flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[220px]">
          <label className="text-[11px] font-medium text-purple-300/80 uppercase tracking-wider">
            Voice Model
          </label>
          {isRenaming && selectedProfile ? (
            <div className="flex items-center gap-1.5 flex-1 max-w-xs">
              <input
                type="text"
                value={renameDraft}
                onChange={(e) => setRenameDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleRenameSubmit();
                  if (e.key === "Escape") setIsRenaming(false);
                }}
                className="flex-1 rounded bg-[#09070f] border border-violet-400 px-2 py-1 text-xs text-purple-50 focus:outline-none"
                autoFocus
              />
              <button
                type="button"
                disabled={isSavingRename || !renameDraft.trim()}
                onClick={() => void handleRenameSubmit()}
                className="p-1.5 rounded bg-violet-600 hover:bg-violet-500 text-white disabled:opacity-45 cursor-pointer"
                title="Save Name"
              >
                <Check className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setIsRenaming(false)}
                className="p-1.5 rounded bg-[#181228] hover:bg-[#241b3b] text-purple-300 cursor-pointer"
                title="Cancel Rename"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          ) : (
            <select
              value={selectedProfileId}
              onChange={(e) => setSelectedProfileId(e.target.value)}
              disabled={isTraining}
              className="rounded-lg bg-[#09070f] border border-[#342754] px-2.5 py-1.5 text-xs text-purple-100 focus:border-violet-400 focus:outline-none min-w-[200px]"
            >
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} ({Math.max(1, Math.round(p.size_bytes / 1024))} KB)
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            disabled={isTraining || isCreatingQuickProfile}
            onClick={() => setShowCreateBox((prev) => !prev)}
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-violet-600/25 hover:bg-violet-600/40 border border-violet-500/45 text-xs text-violet-100 disabled:opacity-45 cursor-pointer"
            title="Create a new voice model from any number of audio files or folders"
          >
            <Plus className="w-3.5 h-3.5 text-fuchsia-300" />
            New Voice Model
          </button>

          <button
            type="button"
            disabled={!selectedProfile || isTraining || isRenaming}
            onClick={() => {
              if (!selectedProfile) return;
              setRenameDraft(selectedProfile.name);
              setIsRenaming(true);
            }}
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-xs text-purple-200 disabled:opacity-45 cursor-pointer"
          >
            <Pencil className="w-3.5 h-3.5 text-violet-400" />
            Rename
          </button>

          <button
            type="button"
            disabled={!selectedProfile || isTraining}
            onClick={() => void startTraining()}
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#181228] hover:bg-[#241b3b] border border-violet-500/40 text-xs text-violet-200 disabled:opacity-45 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 text-fuchsia-400 ${isTraining ? "animate-spin" : ""}`} />
            Re-train
          </button>

          {!confirmDelete ? (
            <button
              type="button"
              disabled={!selectedProfile || isTraining || isDeleting}
              onClick={() => setConfirmDelete(true)}
              className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#181228] hover:bg-rose-500/20 border border-[#342754] hover:border-rose-500/40 text-xs text-purple-200 hover:text-rose-200 disabled:opacity-45 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Delete
            </button>
          ) : (
            <div className="flex items-center gap-1 bg-rose-500/15 border border-rose-500/40 rounded-lg px-2 py-1">
              <span className="text-[11px] text-rose-200">Confirm?</span>
              <button
                type="button"
                disabled={isDeleting}
                onClick={() => void handleDeleteProfile()}
                className="px-2 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-[11px] font-semibold text-white cursor-pointer"
              >
                {isDeleting ? "..." : "Yes"}
              </button>
              <button
                type="button"
                onClick={() => setConfirmDelete(false)}
                className="px-2 py-0.5 rounded bg-[#181228] text-[11px] text-purple-200 cursor-pointer"
              >
                No
              </button>
            </div>
          )}

          <button
            type="button"
            disabled={isTraining}
            onClick={() => void handlePruneCrappyModels()}
            title="Remove low-similarity or lightweight (<500KB) unapproved voice models"
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#181228] hover:bg-amber-500/20 border border-amber-500/35 text-xs text-amber-200 disabled:opacity-45 cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5 text-amber-400" />
            Prune Crappy
          </button>
        </div>
      </div>

      {localError && (
        <div className="p-2.5 rounded-lg bg-rose-500/15 border border-rose-500/35 text-xs text-rose-200 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-300" />
          <span className="flex-1">{localError}</span>
        </div>
      )}

      {/* Create New Voice Model (Multi-File / Folder Drag & Drop, Any Audio Format) */}
      {showCreateBox && (
        <div className="p-3.5 rounded-xl bg-[#0d0a16] border border-violet-500/40 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-violet-200 flex items-center gap-1.5">
              <FolderOpen className="w-4 h-4 text-fuchsia-400" />
              Create Voice Model from Raw Audio Dataset (Any Format, Unlimited Files)
            </span>
            <button
              type="button"
              onClick={() => setShowCreateBox(false)}
              className="p-1 rounded hover:bg-[#1e1730] text-purple-300 cursor-pointer"
              title="Close"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <p className="text-[11px] text-purple-300/75">
            Drop individual files or an entire categorized folder of recordings (WAV, MP3, M4A, AAC, OGG, FLAC, OPUS, WEBM). All clips are combined into a unified voice dataset.
          </p>
          <input
            type="text"
            value={newProfileName}
            onChange={(e) => setNewProfileName(e.target.value)}
            placeholder="New voice model name (e.g., Narrator Deep Voice)..."
            className="w-full rounded-lg bg-[#09070f] border border-[#342754] px-2.5 py-1.5 text-xs text-purple-100 focus:border-violet-400 focus:outline-none"
          />
          <MicRecorder
            compact
            disabled={isCreatingQuickProfile}
            recordLabel="Record Sample"
            uploadLabel="Pick Files / Drop Folder"
            onAudioReady={(wav, name) =>
              handleStageMultipleFiles([{ wavDataUrl: wav, suggestedName: name }])
            }
            onMultipleAudioReady={handleStageMultipleFiles}
          />
          {stagedFiles.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-[11px] text-purple-200">
                <span className="font-medium">
                  Staged Audio Dataset ({stagedFiles.length} {stagedFiles.length === 1 ? "file" : "files"})
                </span>
                <button
                  type="button"
                  onClick={() => setStagedFiles([])}
                  className="text-rose-300 hover:underline cursor-pointer text-[10px]"
                >
                  Clear All
                </button>
              </div>
              <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto">
                {stagedFiles.map((f) => (
                  <span
                    key={f.id}
                    className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-violet-500/20 border border-violet-400/40 text-[11px] text-purple-100"
                  >
                    {f.name}
                    <button
                      type="button"
                      onClick={() =>
                        setStagedFiles((prev) => prev.filter((item) => item.id !== f.id))
                      }
                      className="text-purple-300 hover:text-rose-300 cursor-pointer"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </span>
                ))}
              </div>
              <button
                type="button"
                disabled={isCreatingQuickProfile}
                onClick={() => void handleCreateFromStaged()}
                className="w-full flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 text-xs font-semibold text-white cursor-pointer disabled:opacity-45"
              >
                {isCreatingQuickProfile ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    Synthesizing Voice Profile...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-3.5 h-3.5" />
                    Create Voice Model ({stagedFiles.length} {stagedFiles.length === 1 ? "clip" : "clips"})
                  </>
                )}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Raw Audio Quality & ElevenLabs-Grade Cloning Guide */}
      {selectedProfile && (
        <div className="p-3.5 rounded-xl bg-[#0d0a16] border border-[#2a2042] space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span className="text-xs font-semibold text-purple-100">
                Raw Audio Quality &amp; Cloning Guide
              </span>
              {qualityGuide && (
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                    qualityGuide.quality_score >= 85
                      ? "bg-emerald-500/15 border-emerald-500/35 text-emerald-300"
                      : qualityGuide.quality_score >= 65
                      ? "bg-amber-500/15 border-amber-500/35 text-amber-300"
                      : "bg-rose-500/15 border-rose-500/35 text-rose-300"
                  }`}
                >
                  {qualityGuide.grade} ({qualityGuide.quality_score}/100)
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {qualityGuide && (
                <button
                  type="button"
                  onClick={() => {
                    setEpochs(qualityGuide.recommended_epochs);
                    setLearningRate(qualityGuide.recommended_lr);
                  }}
                  className="px-2.5 py-1 rounded-md bg-emerald-600/20 hover:bg-emerald-600/35 border border-emerald-500/40 text-[11px] font-medium text-emerald-200 cursor-pointer"
                >
                  Apply Optimal Params ({qualityGuide.recommended_epochs} ep · {qualityGuide.recommended_lr} LR)
                </button>
              )}
              <button
                type="button"
                onClick={() => void fetchQualityGuide(selectedProfile.id)}
                disabled={isLoadingGuide}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-[11px] text-purple-200 cursor-pointer disabled:opacity-50"
              >
                <RefreshCw className={`w-3 h-3 ${isLoadingGuide ? "animate-spin" : ""}`} />
                Re-scan
              </button>
            </div>
          </div>

          {qualityGuide && (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                <div className="p-2 rounded bg-[#130e20] border border-[#2a2042]">
                  <span className="text-purple-400 block">Active Speech</span>
                  <span className="font-mono text-purple-100">{qualityGuide.active_speech_sec}s / {qualityGuide.duration_sec}s</span>
                </div>
                <div className="p-2 rounded bg-[#130e20] border border-[#2a2042]">
                  <span className="text-purple-400 block">Signal-to-Noise</span>
                  <span className="font-mono text-purple-100">{qualityGuide.estimated_snr_db} dB</span>
                </div>
                <div className="p-2 rounded bg-[#130e20] border border-[#2a2042]">
                  <span className="text-purple-400 block">Silence Ratio</span>
                  <span className="font-mono text-purple-100">{qualityGuide.silence_pct}%</span>
                </div>
                <div className="p-2 rounded bg-[#130e20] border border-[#2a2042]">
                  <span className="text-purple-400 block">Clipping / Peak</span>
                  <span className="font-mono text-purple-100">{qualityGuide.clipped_pct}% ({qualityGuide.peak_level})</span>
                </div>
              </div>
              <ul className="space-y-1 text-[11px] text-purple-200/85 list-disc list-inside">
                {qualityGuide.tips.map((tip, i) => (
                  <li key={i}>{tip}</li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}

      {/* Main Grid: Training Controls + Loss Curve (Left) | Adversarial Sanity Loop (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* F7: Speaker Embedding Optimization & Loss Curve */}
        <div className="p-3.5 rounded-xl bg-[#0d0a16] border border-[#2a2042] space-y-3.5">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-purple-200 flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-fuchsia-400" />
              Speaker Embedding Optimization
            </h4>
            {trainStatus?.model_path && (
              <span
                className="text-[10px] font-mono px-2 py-0.5 rounded bg-violet-500/15 border border-violet-500/30 text-violet-200 truncate max-w-[160px]"
                title={trainStatus.model_path}
              >
                {trainStatus.model_path.split(/[\\/]/).pop()}
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-purple-200">
                <label htmlFor="voice-epochs-input" className="flex items-center gap-1">
                  Epochs
                  <span
                    className="text-violet-400 cursor-help"
                    title="Number of training passes over your audio dataset (1–100). More epochs = closer voice match, but takes longer. Start with 10 for clean studio audio, 20–30 for varied/noisy recordings, or 50+ for strong accents."
                  >
                    <Info className="w-3.5 h-3.5" />
                  </span>
                </label>
                <input
                  id="voice-epochs-input"
                  type="number"
                  min={1}
                  max={100}
                  value={epochs}
                  disabled={isTraining}
                  onChange={(e) =>
                    setEpochs(Math.max(1, Math.min(100, Number(e.target.value) || 1)))
                  }
                  className="w-16 rounded bg-[#09070f] border border-[#342754] px-2 py-0.5 text-right font-mono text-xs text-purple-100"
                />
              </div>
              <input
                type="range"
                min={1}
                max={100}
                step={1}
                value={epochs}
                disabled={isTraining}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full accent-violet-500"
              />
              <p className="text-[10px] text-purple-300/65 leading-tight">
                10 = clean audio · 20–30 = varied/noisy · 50+ = heavy accent match
              </p>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-purple-200">
                <label htmlFor="voice-lr-input" className="flex items-center gap-1">
                  Learning Rate
                  <span
                    className="text-violet-400 cursor-help"
                    title="How fast the model adjusts per pass (0.00001–0.05). Default 0.0005 is balanced. Lower (0.0002) = slower & steadier; higher (0.002) = faster but can overshoot. If sanity similarity drops, halve it."
                  >
                    <Info className="w-3.5 h-3.5" />
                  </span>
                </label>
                <span className="text-[10px] text-purple-300/70 font-mono">
                  Iter #{iteration}
                </span>
              </div>
              <input
                id="voice-lr-input"
                type="number"
                min={0.00001}
                max={0.05}
                step={0.00005}
                value={learningRate}
                disabled={isTraining}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  if (Number.isFinite(val) && val > 0) {
                    setLearningRate(Math.min(0.05, Math.max(0.00001, val)));
                  }
                }}
                className="w-full rounded bg-[#09070f] border border-[#342754] px-2.5 py-1.5 font-mono text-xs text-purple-100 focus:border-violet-400 focus:outline-none"
              />
              <p className="text-[10px] text-purple-300/65 leading-tight">
                0.0005 default · 0.0002 steady · halve if voice sounds distorted
              </p>
            </div>
          </div>

          {/* Llama 3.2 Audio Dataset Guidance Prompt */}
          <div className="p-2.5 rounded-lg bg-[#09070f] border border-[#2a2042] space-y-2">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="voice-dataset-prompt"
                className="text-[11px] font-medium text-purple-200 flex items-center gap-1.5"
              >
                <Sparkles className="w-3.5 h-3.5 text-fuchsia-400" />
                Describe Audio Dataset &amp; Goal (Llama 3.2 Enhanced)
              </label>
              <button
                type="button"
                disabled={!datasetDescription.trim() || isEnhancingDataset || isTraining}
                onClick={() => void handleEnhanceDatasetPrompt()}
                className="flex items-center gap-1 px-2 py-1 rounded bg-[#181228] hover:bg-[#241b3b] border border-violet-500/40 text-[10px] font-semibold text-violet-200 disabled:opacity-45 cursor-pointer"
              >
                {isEnhancingDataset ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Sparkles className="w-3 h-3 text-fuchsia-400" />
                )}
                {isEnhancingDataset ? "Analyzing..." : "Enhance w/ Llama 3.2"}
              </button>
            </div>
            <textarea
              id="voice-dataset-prompt"
              rows={2}
              value={datasetDescription}
              disabled={isTraining}
              onChange={(e) => setDatasetDescription(e.target.value)}
              placeholder="Tell the studio how to use your audio files (e.g., '3 indoor recordings of a calm warm baritone male voice, keep natural pacing and slight room warmth')..."
              className="w-full rounded bg-[#110d1b] border border-[#2f234b] focus:border-violet-400 focus:outline-none p-2 text-[11px] text-purple-50 placeholder-purple-400/45 resize-none"
            />
            {datasetEnhancement && (
              <div className="p-2 rounded bg-violet-500/10 border border-violet-500/30 space-y-1.5 text-[11px]">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-violet-200">
                    Llama 3.2 Guidance ({datasetEnhancement.enhancedBy === "ollama" ? "AI" : "Heuristic"})
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setEpochs(Math.max(1, Math.min(100, datasetEnhancement.recommendedEpochs)));
                      setLearningRate(datasetEnhancement.recommendedLr);
                    }}
                    className="px-2 py-0.5 rounded bg-violet-600 hover:bg-violet-500 text-[10px] font-semibold text-white cursor-pointer"
                  >
                    Apply ({datasetEnhancement.recommendedEpochs} ep · LR {datasetEnhancement.recommendedLr})
                  </button>
                </div>
                <p className="text-purple-100/90">{datasetEnhancement.summary}</p>
                {datasetEnhancement.speakerCharacteristics && (
                  <p className="text-purple-300/80">
                    <strong>Speaker:</strong> {datasetEnhancement.speakerCharacteristics}
                  </p>
                )}
                {datasetEnhancement.notes && (
                  <p className="text-purple-300/75">{datasetEnhancement.notes}</p>
                )}
              </div>
            )}
          </div>

          <button
            type="button"
            disabled={!selectedProfile || isTraining}
            onClick={() => void startTraining()}
            className="w-full flex items-center justify-center gap-2 py-2 px-3 rounded-lg bg-gradient-to-r from-violet-600 to-purple-600 hover:from-violet-500 hover:to-purple-500 disabled:opacity-45 disabled:cursor-not-allowed text-xs font-semibold text-white violet-cta-glow cursor-pointer"
          >
            {isTraining ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Training Epoch {trainStatus?.current_epoch ?? 0} / {trainStatus?.total_epochs || epochs}...
              </>
            ) : (
              <>
                <Sparkles className="w-3.5 h-3.5" />
                {trainStatus?.status === "done" ? "Re-train Voice Model" : "Train Voice Model"}
              </>
            )}
          </button>

          {/* Progress & Metrics Strip */}
          <div className="space-y-2">
            <div className="w-full h-1.5 rounded-full bg-[#09070f] overflow-hidden border border-[#241b38]">
              <div
                className="h-full bg-gradient-to-r from-violet-500 to-fuchsia-400 transition-all duration-300"
                style={{
                  width: `${
                    trainStatus && trainStatus.total_epochs > 0
                      ? Math.min(
                          100,
                          Math.round((trainStatus.current_epoch / trainStatus.total_epochs) * 100)
                        )
                      : 0
                  }%`,
                }}
              />
            </div>
            <div className="grid grid-cols-3 gap-2 text-[11px]">
              <div className="p-2 rounded bg-[#09070f] border border-[#241b38]">
                <span className="text-purple-300/65 block">Epoch</span>
                <span className="font-mono text-purple-100 font-semibold">
                  {trainStatus?.current_epoch ?? 0} / {trainStatus?.total_epochs || epochs}
                </span>
              </div>
              <div className="p-2 rounded bg-[#09070f] border border-[#241b38]">
                <span className="text-purple-300/65 block">Best Loss</span>
                <span className="font-mono text-fuchsia-300 font-semibold">
                  {lossHistory.length > 0 ? trainStatus!.best_loss.toFixed(4) : "—"}
                </span>
              </div>
              <div className="p-2 rounded bg-[#09070f] border border-[#241b38]">
                <span className="text-purple-300/65 block">Active LR</span>
                <span className="font-mono text-violet-300 font-semibold">
                  {(trainStatus?.learning_rate ?? learningRate).toExponential(1)}
                </span>
              </div>
            </div>
          </div>

          {/* Live SVG Loss Curve */}
          <div className="p-2.5 rounded-lg bg-[#09070f] border border-[#2a2042] space-y-1">
            <div className="flex items-center justify-between text-[11px] text-purple-300/75">
              <span>Training Loss Curve</span>
              {lossHistory.length > 0 && (
                <span className="font-mono text-fuchsia-300">
                  Latest: {lossHistory[lossHistory.length - 1].toFixed(4)}
                </span>
              )}
            </div>
            {lossHistory.length === 0 ? (
              <div className="h-[130px] flex items-center justify-center text-[11px] text-purple-300/50">
                Start training to view real-time epoch loss convergence.
              </div>
            ) : (
              <svg
                viewBox={`0 0 ${svgChart.width} ${svgChart.height}`}
                className="w-full h-[130px] overflow-visible"
                role="img"
                aria-label="Voice training loss curve"
              >
                <defs>
                  <linearGradient id="lossAreaGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#a855f7" stopOpacity="0.35" />
                    <stop offset="100%" stopColor="#a855f7" stopOpacity="0.0" />
                  </linearGradient>
                </defs>

                {[0, 0.5, 1].map((frac) => {
                  const y = svgChart.padT + frac * svgChart.plotH;
                  const labelVal = svgChart.maxL - frac * (svgChart.maxL - svgChart.minL);
                  return (
                    <g key={frac}>
                      <line
                        x1={svgChart.padL}
                        y1={y}
                        x2={svgChart.padL + svgChart.plotW}
                        y2={y}
                        stroke="#251b3b"
                        strokeDasharray="3 3"
                      />
                      <text
                        x={svgChart.padL - 5}
                        y={y + 3}
                        textAnchor="end"
                        fill="#a78bfa"
                        fontSize="9"
                        fontFamily="monospace"
                      >
                        {labelVal.toFixed(3)}
                      </text>
                    </g>
                  );
                })}

                {svgChart.areaPath && (
                  <path d={svgChart.areaPath} fill="url(#lossAreaGrad)" />
                )}
                {svgChart.polyline && (
                  <polyline
                    fill="none"
                    stroke="#e879f9"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    points={svgChart.polyline}
                  />
                )}
                {svgChart.points.map((pt) => (
                  <circle
                    key={pt.epoch}
                    cx={pt.x}
                    cy={pt.y}
                    r={svgChart.points.length > 25 ? 2 : 3}
                    fill="#f0abfc"
                    stroke="#09070f"
                    strokeWidth="1"
                  >
                    <title>{`Epoch ${pt.epoch}: ${pt.val.toFixed(4)}`}</title>
                  </circle>
                ))}

                <text
                  x={svgChart.padL}
                  y={svgChart.height - 4}
                  fill="#9370db"
                  fontSize="9"
                  fontFamily="monospace"
                >
                  Ep 1
                </text>
                <text
                  x={svgChart.padL + svgChart.plotW}
                  y={svgChart.height - 4}
                  textAnchor="end"
                  fill="#9370db"
                  fontSize="9"
                  fontFamily="monospace"
                >
                  Ep {lossHistory.length}
                </text>
              </svg>
            )}
          </div>
        </div>

        {/* F8: Adversarial Sanity Test Loop & A/B Playback */}
        <div className="p-3.5 rounded-xl bg-[#0d0a16] border border-[#2a2042] space-y-3.5">
          <div className="flex items-center justify-between gap-2">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-purple-200 flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 text-violet-400" />
              Adversarial Sanity Test Loop
              <span
                className="text-violet-400 cursor-help"
                title="Tests your trained voice against your original reference audio using cosine similarity. On Redo, Learning Rate decays by 0.6x so extra samples refine the voice without overwriting it."
              >
                <Info className="w-3.5 h-3.5" />
              </span>
            </h4>
            <span className="text-[11px] font-mono text-purple-300/75">
              Iteration {iteration}/{MAX_SANITY_ITERATIONS}
            </span>
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={testText}
              onChange={(e) => {
                const next = e.target.value;
                testTextRef.current = next;
                setTestText(next);
              }}
              placeholder="Sanity test phrase..."
              className="flex-1 rounded-lg bg-[#09070f] border border-[#2f234b] px-2.5 py-1.5 text-xs text-purple-50 focus:border-violet-400 focus:outline-none"
            />
            <button
              type="button"
              disabled={!selectedProfile || isEvaluating || isTraining}
              onClick={() => void runEvaluation(selectedProfileId, iteration)}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a132b] hover:bg-[#261c3f] border border-violet-500/45 text-xs font-semibold text-violet-200 disabled:opacity-45 cursor-pointer shrink-0"
            >
              {isEvaluating ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Volume2 className="w-3.5 h-3.5 text-fuchsia-400" />
              )}
              {isEvaluating ? "Testing..." : "Run Sanity Test"}
            </button>
          </div>

          {/* Similarity Score & Threshold Badge */}
          {evalResult ? (
            <div className="p-3 rounded-lg bg-[#09070f] border border-[#2a2042] flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="flex items-baseline gap-2">
                  <span className="text-2xl font-bold text-purple-50 font-mono">
                    {Math.round(evalResult.similarity_score)}%
                  </span>
                  <span className="text-[11px] text-purple-300/70 font-mono">
                    Raw Cosine: {evalResult.raw_cosine.toFixed(4)}
                  </span>
                </div>
                <p className="text-[11px] text-purple-300/75 mt-0.5">
                  Recommendation:{" "}
                  <span className="text-purple-100 font-medium">
                    {evalResult.recommendation.replace(/_/g, " ")}
                  </span>
                </p>
              </div>
              <span className={`px-3 py-1 rounded-full border text-xs font-semibold ${tierStyle}`}>
                {evalResult.badge}
              </span>
            </div>
          ) : (
            <div className="p-3 rounded-lg bg-[#09070f] border border-[#2a2042] text-xs text-purple-300/65">
              Train the voice model or click <strong className="text-purple-200">Run Sanity Test</strong> to evaluate cosine similarity and compare A/B audio.
            </div>
          )}

          {/* A/B Audio Playback */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div className="p-2.5 rounded-lg bg-[#09070f] border border-[#251b3b] space-y-1.5">
              <div className="flex items-center justify-between text-[11px] text-purple-200">
                <span className="font-medium">A: Original Reference</span>
                {originalAudio?.duration_sec ? (
                  <span className="font-mono text-purple-300/65">
                    {originalAudio.duration_sec.toFixed(1)}s
                  </span>
                ) : null}
              </div>
              {evalResult?.original_audio_b64 || originalAudio?.audio_b64 ? (
                <audio
                  ref={audioARef}
                  controls
                  src={evalResult?.original_audio_b64 || originalAudio?.audio_b64}
                  className="w-full h-8"
                />
              ) : (
                <p className="text-[11px] text-purple-300/50 py-1">Loading original clip...</p>
              )}
            </div>

            <div className="p-2.5 rounded-lg bg-[#09070f] border border-[#251b3b] space-y-1.5">
              <div className="flex items-center justify-between text-[11px] text-purple-200">
                <span className="font-medium">B: Synthesized Sanity Clip</span>
                {evalResult && (
                  <span className="font-mono text-fuchsia-300">
                    Iter #{iteration}
                  </span>
                )}
              </div>
              {evalResult?.synthesized_audio_b64 ? (
                <audio
                  ref={audioBRef}
                  controls
                  src={evalResult.synthesized_audio_b64}
                  className="w-full h-8"
                />
              ) : (
                <p className="text-[11px] text-purple-300/50 py-1">
                  Run Sanity Test to synthesize comparison clip.
                </p>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              disabled={!evalResult?.synthesized_audio_b64 || !(evalResult?.original_audio_b64 || originalAudio?.audio_b64)}
              onClick={() => void handlePlayABSequence()}
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#181228] hover:bg-[#241b3b] border border-[#342754] text-xs text-purple-200 disabled:opacity-45 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5 text-violet-400" />
              {isPlayingAB ? "Playing A → B..." : "Play A then B"}
            </button>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={!evalResult || isTraining || accepted}
                onClick={() => void handleApproveModel()}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-semibold cursor-pointer disabled:opacity-45 ${
                  accepted
                    ? "bg-emerald-600/30 border-emerald-400/60 text-emerald-100"
                    : "bg-emerald-600/20 hover:bg-emerald-600/35 border-emerald-500/45 text-emerald-200"
                }`}
              >
                <CheckCircle2 className="w-3.5 h-3.5" />
                {accepted ? "Approved & Kept" : "Accept & Keep Best"}
              </button>

              <button
                type="button"
                disabled={!selectedProfile || isTraining || iteration >= MAX_SANITY_ITERATIONS}
                onClick={() => {
                  setAccepted(false);
                  setRedoOpen((prev) => !prev);
                }}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-fuchsia-600/20 hover:bg-fuchsia-600/35 border border-fuchsia-500/45 text-xs font-semibold text-fuchsia-200 disabled:opacity-45 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Redo
              </button>
            </div>
          </div>

          {iteration >= MAX_SANITY_ITERATIONS && !accepted && (
            <p className="text-[11px] text-amber-300/90 bg-amber-500/10 border border-amber-500/30 rounded-lg p-2">
              Maximum sanity test iterations ({MAX_SANITY_ITERATIONS}) reached. You may accept the current model or manually adjust epochs/LR and re-train.
            </p>
          )}

          {/* Redo Drawer: Extra Sample Recording + Decayed LR Re-train */}
          {redoOpen && iteration < MAX_SANITY_ITERATIONS && (
            <div className="p-3 rounded-lg bg-[#151024] border border-fuchsia-500/40 space-y-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-fuchsia-200">
                  Redo Adversarial Loop — Record Another Sample & Adjust LR
                </span>
                <span className="font-mono text-[11px] text-purple-300">
                  Next: Iter #{iteration + 1} · LR {adjustedRedoLr}
                </span>
              </div>
              <p className="text-[11px] text-purple-300/75">
                Record or attach an additional voice sample to enrich speaker conditioning, then re-train with decayed learning rate ({learningRate} → {adjustedRedoLr}).
              </p>

              <MicRecorder
                compact
                disabled={isTraining}
                recordLabel="Record Extra Sample"
                uploadLabel="Attach Audio / Folder"
                onAudioReady={(wavDataUrl, suggestedName) =>
                  setExtraSamples((prev) => [
                    ...prev,
                    { id: `extra-${Date.now()}-${prev.length}`, name: suggestedName, dataUrl: wavDataUrl },
                  ])
                }
                onMultipleAudioReady={(files) =>
                  setExtraSamples((prev) => [
                    ...prev,
                    ...files.map((f, idx) => ({
                      id: `extra-${Date.now()}-${prev.length + idx}`,
                      name: f.suggestedName,
                      dataUrl: f.wavDataUrl,
                    })),
                  ])
                }
              />

              {extraSamples.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {extraSamples.map((s) => (
                    <span
                      key={s.id}
                      className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-violet-500/20 border border-violet-400/40 text-[11px] text-purple-100"
                    >
                      {s.name}
                      <button
                        type="button"
                        onClick={() =>
                          setExtraSamples((prev) => prev.filter((item) => item.id !== s.id))
                        }
                        className="text-purple-300 hover:text-rose-300 cursor-pointer"
                        title="Remove sample"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </span>
                  ))}
                </div>
              )}

              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setRedoOpen(false)}
                  className="px-2.5 py-1.5 rounded-lg bg-[#0d0a16] border border-[#2a2042] text-xs text-purple-300 cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={isTraining}
                  onClick={() =>
                    void startTraining({
                      overrideLr: adjustedRedoLr,
                      samples: extraSamples.map((s) => s.dataUrl),
                      nextIteration: iteration + 1,
                    })
                  }
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-fuchsia-600 to-violet-600 hover:from-fuchsia-500 hover:to-violet-500 text-xs font-semibold text-white violet-cta-glow cursor-pointer"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  Re-train with Adjusted LR
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
