export type AppTab = "photo" | "video" | "voice";

export type ToolType = "pan" | "brush" | "eraser" | "lasso" | "rect" | "ellipse";

export type SelectionMode = "add" | "subtract";

export type WorkspaceMode = "target" | "source";

export type ParameterMode = "auto" | "manual";

export type AutoPresetId =
  | "exact_blend"
  | "natural_harmonize"
  | "creative_adapt"
  | "subtle_retouch"
  | "realistic_replace"
  | "creative_transform";

export interface CopiedStamp {
  id: string;
  name: string;
  dataUrl: string;
  width: number;
  height: number;
  sourceName: string;
}

export interface StampPlacement {
  x: number;
  y: number;
  width: number;
  height: number;
  rotationDeg: number;
  previewOpacity: number;
}

export interface EditLayer {
  id: string;
  name: string;
  imageUrl: string;
  rawPrompt: string;
  usedPrompt: string;
  negativePrompt: string;
  seed: number;
  modelId: string;
  elapsedMs: number;
  enhancedBy: "ollama" | "fallback" | "direct";
  opacity: number;
  visible: boolean;
  cropBox: [number, number, number, number];
}

export interface EnhancedPromptResult {
  positivePrompt: string;
  negativePrompt: string;
  presetId: AutoPresetId;
  presetLabel: string;
  recommendedStrength: number;
  recommendedGuidance: number;
  recommendedSteps: number;
  recommendedFeatherPx: number;
  recommendedColorMatch: number;
  reasoning: string;
  enhancedBy: "ollama" | "fallback";
  model: string;
  warning?: string;
}

export interface HealthResponse {
  server: string;
  ollama: {
    reachable: boolean;
    model: string;
    modelAvailable: boolean;
    availableModels: string[];
    error?: string;
  };
  aiWorker: {
    reachable: boolean;
    status: string;
    mode?: string;
    cuda_available?: boolean;
    gpu_name?: string;
    vram_total_mb?: number;
    vram_free_mb?: number;
    configured_model?: string;
    loaded_model?: string | null;
    error?: string;
  };
}

export interface VideoScene {
  id: string;
  sceneNumber: number;
  title: string;
  description: string;
  subjectAction?: string;
  narration?: string;
  shotType?: string;
  cameraDirection: string;
  lighting?: string;
  colorGrade?: string;
  durationSec: number;
  mood: string;
  referenceImageUrl?: string;
  videoUrl?: string;
  status: "idle" | "generating" | "done" | "error" | "aborted";
  error?: string;
  seed?: number;
  elapsedMs?: number;
  recommendedFantasize?: number;
  recommendedMotion?: number;
  recommendedGuidance?: number;
  recommendedStyle?: string;
  firstFramePreviewUrl?: string;
  characterLines?: SceneCharacterLine[];
  sfxLayers?: SceneSfxLayer[];
  sfxEnabled?: boolean;
  generatedSfxAudioB64?: string;
  generatedSfxPrompt?: string;
  dialogueScript?: string;
  dialogueLlamaEnabled?: boolean;
  sceneAudioB64?: string;
  sceneAudioVerified?: boolean;
  transition?: SceneTransition;
  compiledBackend?: string;
  cacheHit?: boolean;
}

export interface VoiceProfile {
  id: string;
  name: string;
  path: string;
  size_bytes: number;
}

export interface CharacterDialogue {
  id: string;
  characterName: string;
  profileId: string;
  modulationPrompt: string;
  text: string;
  pitchShiftSemitones: number;
  speedFactor: number;
  reverb: number;
  reasoning?: string;
  audioUrl?: string;
  status: "idle" | "generating" | "done" | "error";
  error?: string;
}

// ── R1: GAN-Assisted Stamp Blending Contracts ─────────────────────────

export interface StampBlendAssistRequest {
  targetImageB64?: string;
  sourceStampB64?: string;
  prompt: string;
  regionCoveragePct?: number;
  targetContext?: string;
  stampContext?: string;
}

export interface StampBlendAssistResponse {
  positivePrompt: string;
  negativePrompt: string;
  presetId: AutoPresetId;
  presetLabel: string;
  recommendedStrength: number;
  recommendedGuidance: number;
  recommendedSteps: number;
  recommendedFeatherPx: number;
  recommendedColorMatch: number;
  hasFaceHint?: boolean;
  reasoning: string;
  enhancedBy: "ollama" | "fallback";
  model: string;
  warning?: string;
}

export interface GanRefineBlendRequest {
  targetImageB64: string;
  blendedImageB64: string;
  maskB64: string;
  featherPx?: number;
  runGfpgan?: boolean;
  runLamaEdge?: boolean;
  edgeBandPx?: number;
  colorMatchStrength?: number;
}

export interface GanRefineBlendResponse {
  resultB64: string;
  result_b64?: string;
  facesDetected: number;
  gfpganApplied: boolean;
  lamaApplied: boolean;
  elapsedMs: number;
}

// ── R2: Voice Training & Adversarial Sanity Loop Contracts ────────────

export type VoiceTrainingState = "idle" | "training" | "done" | "error";

export interface VoiceTrainRequest {
  profileId: string;
  epochs?: number;
  learningRate?: number;
  additionalSamplesB64?: string[];
  datasetDescription?: string;
}

export interface VoiceTrainResponse {
  job_id: string;
  profile_id: string;
  status: "training" | "done" | "error";
  epochs: number;
  learning_rate: number;
}

export interface VoiceTrainStatus {
  profile_id: string;
  status: VoiceTrainingState;
  current_epoch: number;
  total_epochs: number;
  loss_history: number[];
  best_loss: number;
  learning_rate: number;
  similarity_score?: number;
  model_path?: string;
  error?: string;
}

export type VoiceEvaluateTier = "excellent" | "good" | "poor";
export type VoiceEvaluateRecommendation =
  | "accept"
  | "retrain_recommended"
  | "redo_sample_recommended";

export interface VoiceEvaluateResponse {
  profile_id: string;
  similarity_score: number;
  raw_cosine: number;
  tier: VoiceEvaluateTier;
  badge: string;
  original_audio_b64: string;
  synthesized_audio_b64: string;
  recommendation: VoiceEvaluateRecommendation;
}

export interface VoiceProfileAudioResponse {
  profile_id: string;
  audio_b64: string;
  sample_rate: number;
  duration_sec: number;
}

// ── R3: Video Optimization & Per-Character Scene Voices Contracts ─────

export type SceneTransition = "cut" | "crossfade" | "fade";

export interface SceneCharacterLine {
  id: string;
  characterName: string;
  profileId: string;
  text: string;
  audioB64?: string;
  gapAfterSec?: number;
  volume?: number;
  includeInComposite?: boolean;
}

export interface SceneSfxLayer {
  sfxId: SfxId;
  volume: number;
}

export interface VideoPreviewStatus {
  request_id: string;
  status: "pending" | "generating" | "done" | "error";
  first_frame_b64?: string;
  progress: number;
}

// ── R4: Procedural SFX Library & AI Music Generation Contracts ────────

export type SfxId =
  | "rain"
  | "birds"
  | "dog_barking"
  | "cat_meowing"
  | "ocean_waves"
  | "city_traffic"
  | "forest_ambience"
  | "wind"
  | "thunder"
  | "campfire_crackling";

export interface SfxItem {
  id: SfxId;
  label: string;
  filename: string;
  duration_sec: number;
  sample_rate: number;
  cached: boolean;
}

export interface SfxAudioResponse {
  id: SfxId;
  label: string;
  audio_b64: string;
  sample_rate: number;
  duration_sec: number;
}

export type MusicMode = "auto" | "manual" | "hybrid";
export type MusicVariant = "karaoke" | "full_song" | "instrumental";

export interface MusicPlanRequest {
  prompt: string;
  mode: MusicMode;
  lyrics?: string;
  bpm?: number;
  musicalKey?: string;
  genre?: string;
  durationSec?: number;
}

export interface MusicPlanResponse {
  title: string;
  lyrics: string;
  bpm: number;
  musicalKey: string;
  genre: string;
  instrumentPrompt: string;
  vocalStyle: string;
  enhancedBy: "ollama" | "fallback";
  model: string;
}

export interface MusicGenerateRequest {
  mode: MusicMode;
  variant: MusicVariant;
  prompt: string;
  lyrics?: string;
  bpm?: number;
  musicalKey?: string;
  genre?: string;
  voiceProfileId?: string;
  durationSec?: number;
}

export interface MusicGenerateResponse {
  job_id: string;
  status: string;
  variant: MusicVariant;
  mode: MusicMode;
  audio_b64?: string;
  instrumental_b64?: string;
  karaoke_b64?: string;
  vocal_b64?: string;
  duration_sec: number;
  sample_rate: number;
}

export interface MusicJobStatus {
  job_id: string;
  status: "queued" | "generating" | "done" | "error";
  progress: number;
  stage?: string;
  variant?: MusicVariant;
  audio_b64?: string;
  error?: string;
}

export type SongEngine = "acestep" | "legacy";
export type AceStepQuality = "draft" | "balanced" | "high" | "ultra";

export interface AceStepSongRequest {
  prompt: string;
  lyrics?: string;
  durationSec: number;
  anchorKey: string;
  chordProg: string[];
  songStructure?: string;
  riffDirections?: string;
  includeStems?: boolean;
  allowRiffs: boolean;
  bpm?: number;
  inferenceSteps?: number;
  shift?: number;
  guidanceScale?: number;
  variant: MusicVariant;
  quality: AceStepQuality;
  voiceProfileId?: string;
  seed?: number;
  asyncJob?: boolean;
}

export interface AceStepSongResponse {
  audio_b64: string;
  instrumental_b64?: string;
  karaoke_b64?: string;
  vocal_b64?: string;
  sample_rate: number;
  duration_actual: number;
  generated_by: string;
  model: string;
  dtype?: string;
  chord_fragment?: string;
  lrc_timestamps?: string | null;
}

export interface AceStepJobStatus {
  status: "pending" | "running" | "done" | "error";
  progress?: number;
  result?: AceStepSongResponse;
  error?: string;
}

export interface ChordOptimizeResponse {
  optimizedChords: string[];
  explanation: string;
  suggestedScale: string;
  songStructure?: string;
  riffIdeas: string[];
  riffDirections?: string;
  title?: string;
  instrumentPrompt?: string;
  vocalStyle?: string;
  lyrics?: string;
  recommendedBpm?: number;
  recommendedGenre?: string;
  recommendedDurationSec?: number;
  recommendedSteps?: number;
  recommendedShift?: number;
  recommendedGuidance?: number;
  enhancedBy: "ollama" | "fallback";
  model?: string;
  warning?: string;
}
