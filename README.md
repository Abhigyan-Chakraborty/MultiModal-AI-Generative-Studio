# Nay's Imaginations — Generative AI Multimedia Studio

<p align="center">
  <img src="frontend/public/nays-logo.png" alt="Nay's Imaginations Logo" width="180" />
</p>

<p align="center">
  <strong>Full-Stack Local Multimodal Generative Studio: Regional Photo Inpainting &amp; LAB/Laplacian Stamp Blending • AnimateDiff Video Director &amp; Multi-Speaker Dialogue Synthesis • Heavy-Weight XTTS v2 Voice Cloning • ACE-Step 1.5 SFT Studio Music &amp; Stems</strong>
</p>

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [System Architecture & Data Flow](#2-system-architecture--data-flow)
3. [Complete Repository Layout (Top-to-Bottom)](#3-complete-repository-layout-top-to-bottom)
4. [AI Model Inventory & Storage Footprint](#4-ai-model-inventory--storage-footprint)
5. [Python AI Worker Modules & Performance Profile (`ai-worker/`)](#5-python-ai-worker-modules--performance-profile-ai-worker)
6. [Express TypeScript BFF & Ollama Intelligence (`server/src/`)](#6-express-typescript-bff--ollama-intelligence-serversrc)
7. [React + Tailwind v4 Frontend (`frontend/src/`) & Desktop Launcher (`launcher/`)](#7-react--tailwind-v4-frontend-frontendsrc--desktop-launcher-launcher)
8. [Logo Usage, Branding & Design Tokens](#8-logo-usage-branding--design-tokens)
9. [Ollama (`llama3.2`) Dependencies & Fallback Design](#9-ollama-llama32-dependencies--fallback-design)
10. [GPU vs. CPU Dependencies & 6 GB VRAM Orchestration](#10-gpu-vs-cpu-dependencies--6-gb-vram-orchestration)
11. [Parameter Tuning Reference Across All Studios](#11-parameter-tuning-reference-across-all-studios)
12. [Installation & Local Setup](#12-installation--local-setup)
13. [Verification & Testing Architecture](#13-verification--testing-architecture)
14. [Pushing Safely to GitHub (Recruiter-Ready Guide)](#14-pushing-safely-to-github-recruiter-ready-guide)

---

## 1. Project Overview

**Nay's Imaginations** is a local-first creative workstation engineered to run state-of-the-art diffusion, GAN, LLM, TTS, and neural audio models concurrently on consumer hardware (**6 GB NVIDIA RTX 3050 Laptop GPU + 16 GB system RAM**) without cloud API lock-in or GPU out-of-memory crashes.

Core studios unified inside a single React application:
- **Photo Studio**: Masked regional inpainting, maskless whole-image editing, Copy-from-Source stamp extraction with rotation/resize, CIE LAB tone matching + 5-level Laplacian Pyramid compositing, **LaMa** feed-forward object removal, **Real-ESRGAN 4×** upscaling, **GFPGAN v1.4** masked-face restoration, and HEIC/HEIF/AVIF/RAW-safe decoding.
- **Video Director Studio**: Storyboard-driven text/reference-to-video generation (**AnimateDiff** / **AnimateDiff-Lightning** / **SD 1.5 Cinematic Motion**), progressive first-frame preview streaming, multi-scene FFmpeg concatenation with transitions, **Llama 3.2** character dialogue planning, per-scene voice assignment & auditioning, procedural SFX mixing, and AI soundtrack scoring.
- **Voice Clone & Studio Synthesis**: **Coqui XTTS v2** voice cloning with full-dataset RMS/clipping-filtered voiced-window extraction, a trainable **heavy-weight PyTorch residual Speaker Adapter (`_SpeakerAdapterNet`, ~21 MB `.cond.pt` checkpoints)**, candidate pruning, user A/B Resemblyzer cosine similarity evaluation, explicit model approval/pruning controls, multi-turn Podcast generator, and **edge-tts** neural voice fallback.
- **Music & SFX Studio**: **ACE-Step 1.5** (`acestep-v15-sft` 2B DiT + `acestep-5Hz-lm-1.7B` CoT semantic audio planner + `Qwen3-Embedding-0.6B` + `AutoencoderOobleck` 48 kHz VAE), Llama 3.2 full-field auto-population (title, chords, riffs, structure, lyrics, BPM, steps, shift, guidance), separate downloadable **Full Song / Instrumental / Karaoke** stems, **MusicGen-Small** (`facebook/musicgen-small`) fallback, and a cached procedural DSP **Ambient Sound Effects** engine.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart LR
    UI["React 19 + Vite UI<br/>(frontend/src, :5173 dev or served by :3001)"]
    WIN["C# WinForms Launcher<br/>(launcher/NaysImaginationsLauncher.cs -> .exe)"]
    BFF["Express TypeScript BFF<br/>(server/src, :3001)<br/>node:http Connection:close proxy"]
    OLL["Ollama Local LLM<br/>(:11434, llama3.2)<br/>keep_alive: 0"]
    AIW["Python FastAPI AI Worker<br/>(ai-worker/, :8000)<br/>CUDA 12.4 / CPU Fallback"]
    VRAM["VRAMManager Singleton<br/>gpu_lock -> subsystem._lock -> _registry_lock<br/>Exclusive 6 GB GPU Residency"]

    WIN -->|Spawns & health-checks| BFF
    WIN -->|Spawns & health-checks| AIW
    WIN -->|Detects| OLL
    UI <-->|REST / JSON / Base64 Data URLs| BFF
    BFF <-->|JSON Structured Prompts<br/>unloads immediately| OLL
    BFF <-->|node:http requests<br/>no undici socket resets| AIW
    AIW --> VRAM
    VRAM --> P1["pipeline_manager<br/>SD 1.5 Inpaint / Img2Img"]
    VRAM --> P2["gan_tools<br/>LaMa / Real-ESRGAN / GFPGAN"]
    VRAM --> P3["video_pipeline<br/>AnimateDiff / Cinematic SD 1.5"]
    VRAM --> P4["voice_pipeline<br/>XTTS v2 / YourTTS / Resemblyzer"]
    VRAM --> P5["acestep_pipeline & music_pipeline<br/>ACE-Step 1.5 SFT+LM / MusicGen"]
```

---

## 3. Complete Repository Layout (Top-to-Bottom)

| Path | Language / Runtime | Role |
|---|---|---|
| `README.md` | Markdown | Full architecture, model, module, parameter, GPU/CPU, and setup docs |
| `requirements.txt` | pip (`-r`) | Root Python dependency entrypoint delegating to `ai-worker/requirements.txt` |
| `package.json` | npm scripts | Root workspace coordinator (`install:all`, `dev:*`, `test:*`, `build`) |
| `.env.example` | Dotenv | Default ports, timeouts, Ollama config, SD inpaint model IDs, `MOCK_INPAINT` |
| `start-dev.ps1` | PowerShell | Launches AI worker (`:8000`), Express BFF (`:3001`), and Vite (`:5173`) in separate consoles |
| `launcher/NaysImaginationsLauncher.cs` | C# (.NET WinForms) | Single-click desktop launcher compiling to `Nay's Imaginations.exe` (`--self-test` supported) |
| `launcher/nays-logo.ico`, `nays-logo-original.png` | Icon / PNG | Embedded WinForms window icon and dark matte purple showcase artwork |
| `ai-worker/` | Python 3.11 + FastAPI | GPU/CPU inference engine, DSP audio/image processors, VRAM lock coordinator, checkpoints |
| `ai-worker/ACE-Step-1.5/` | Python (editable pkg) | Official `ACE-Step/ACE-Step-1.5` codebase + downloaded checkpoints (`checkpoints/`) |
| `ai-worker/weights/` | Binary Checkpoints | Local GAN & motion weights (`GFPGANv1.4.pth`, `RealESRGAN_x4plus.pth`, `animatediff-lightning/`) |
| `ai-worker/voice_profiles/` | WAV / `.cond.pt` / JSON | User cloned voice datasets, `.meta` labels, `.train.json` telemetry, `.cond.pt` heavy adapters |
| `ai-worker/sfx_cache/` | WAV | Pre-synthesized 24 kHz looping/one-shot procedural SFX cache |
| `ai-worker/tests/` | `pytest` (68 unit tests) | Unit tests for compositor, VRAM switching, music quality, stamp blending, video, voice training |
| `server/src/` | TypeScript / Express | REST BFF (`:3001`), strict parameter validation, Ollama prompt clients, `node:http` worker proxy |
| `server/tests/` | `tsx --test` (40 tests) | Contract tests for routes, Ollama fallbacks, strict coercion, proxy errors |
| `frontend/src/` | React 19 / TypeScript | Interactive canvas editor, layers, storyboard director, voice cloning UI, music/SFX studio |
| `frontend/public/nays-logo.png` | PNG | Web app icon, topbar badge, and interactive `SplashScreen` centerpiece |
| `e2e_tests/` | `pytest` + Playwright | 4-tier test pyramid (`test_self_check`, `tier1`, `tier2`, `tier3`, `tier4`) + Chromium/Edge UI verification |

---

## 4. AI Model Inventory & Storage Footprint

Models stored locally under `ai-worker/ACE-Step-1.5/checkpoints/`, `ai-worker/weights/`, and HuggingFace Hub cache (`~/.cache/huggingface/hub/`):

| Subsystem | Model / Identifier | Source / Location | Observed Size | Precision & Notes |
|---|---|---|---|---|
| **Music Generation (Primary DiT)** | `ACE-Step/acestep-v15-sft` | `ai-worker/ACE-Step-1.5/checkpoints/acestep-v15-sft` | **4.46 GB** (`4,787,825,604` B) | Non-distilled 2B SFT DiT; supports real CFG, ADG, and 16–50 steps |
| **Music Generation (Turbo Fallback)** | `acestep-v15-turbo` (`ACE-Step/Ace-Step1.5`) | `ai-worker/ACE-Step-1.5/checkpoints/acestep-v15-turbo` | **4.46 GB** | 8-step distilled DiT (ignores CFG, forces `guidance_scale=1.0`, `steps=8`) |
| **Music Semantic Planner (5Hz LM)** | `acestep-5Hz-lm-1.7B` | `ai-worker/ACE-Step-1.5/checkpoints/acestep-5Hz-lm-1.7B` | **3.50 GB** | Generates CoT metadata, captions, language & 5Hz audio semantic tokens |
| **Music Text/Lyrics Encoder** | `Qwen3-Embedding-0.6B` | `ai-worker/ACE-Step-1.5/checkpoints/Qwen3-Embedding-0.6B` | **1.12 GB** | Encodes prompts and `[Verse]`/`[Chorus]` lyrics for ACE-Step DiT |
| **Music Audio Codec VAE** | `AutoencoderOobleck` (`vae`) | `ai-worker/ACE-Step-1.5/checkpoints/vae` | **0.31 GB** | Decodes 25 Hz latent trajectories into 48 kHz stereo waveforms |
| **Music Fallback Engine** | `facebook/musicgen-small` | HF cache (`models--facebook--musicgen-small`) | **2.21 GB** | Autoregressive 32 kHz Transformer fallback with DSP post-processing |
| **Photo Inpainting (Primary)** | `Uminosachi/realisticVisionV51_v51VAE-inpainting` | HF cache | **2.99 GB** | Tuned SD 1.5 photorealistic inpainting UNet + built-in VAE |
| **Photo Inpainting (Fallbacks)** | `runwayml/stable-diffusion-inpainting`, `Lykon/dreamshaper-8-inpainting` | HF cache | **1.99 GB** each | Selectable or fallback SD 1.5 inpainting checkpoints |
| **Photo Img2Img & Video Base** | `SG161222/Realistic_Vision_V5.1_noVAE` | HF cache | **3.97 GB** | Shared base SD 1.5 backbone for whole-image edits & AnimateDiff video |
| **Photo Img2Img Fallback** | `runwayml/stable-diffusion-v1-5` | Env `IMG2IMG_FALLBACK_MODEL_ID` | HuggingFace | Clean SD 1.5 fallback |
| **Photo Face Detailer** | `GFPGANv1.4.pth` + `facexlib` (`resnet34`/`50`) | `ai-worker/weights/GFPGANv1.4.pth` + HF cache | **332.5 MB** (`348,632,874` B) | Runs strictly inside masked face bounding boxes (`>=30%` mask overlap) |
| **Photo 4× Upscaler** | `RealESRGAN_x4plus.pth` (`RRDBNet`) | `ai-worker/weights/RealESRGAN_x4plus.pth` | **63.9 MB** (`67,040,989` B) | 4× super-resolution tiled (`tile=512, tile_pad=10`) |
| **Photo Magic Eraser** | `SimpleLama` (LaMa Fourier Convolutions) | `simple-lama-inpainting` cache | Lightweight GAN | Promptless feed-forward background reconstruction (~100 ms on GPU) |
| **Video Motion Adapters** | `animatediff-lightning` / `guoyww/animatediff-motion-adapter-v1-5-3` | `ai-worker/weights/animatediff-lightning/` + HF cache | **865.7 MB** (`907,702,248` B) | Temporal attention modules for AnimateDiff, with SD 1.5 keyframe fallback |
| **Voice Cloning (Primary)** | `tts-hub/XTTS-v2` + custom `_SpeakerAdapterNet` | HF cache (`models--tts-hub--XTTS-v2`) + `.cond.pt` | **2.01 GB** + **~21.4 MB/voice** | Multilingual 24 kHz zero-shot & fine-tuned adapter cloning |
| **Voice Fallback (CPU)** | `tts_models/multilingual/multi-dataset/your_tts` | Coqui TTS cache | Warmed at startup | Lightweight CPU fallback when XTTS v2 is absent |
| **Speaker Similarity Scorer** | `Resemblyzer` `VoiceEncoder` (optional `speechbrain/spkrec-ecapa-voxceleb`) | Pip package cache | ~17 MB | Cosine similarity scoring on CPU during A/B sanity testing |
| **Neural Multi-Voice TTS** | Microsoft `edge-tts` | Cloud neural voices (online) | N/A | Expressive neural narrators/dialogue (e.g., `Andrew`, `Ava`, `Brian`, `Emma`) |
| **Prompt & Chord Intelligence** | Ollama `llama3.2` (`llama3.2:latest`) | Local Ollama daemon (`:11434`) | ~2.0 GB | JSON structured prompt engineering, chording, riffs, lyrics, scene scripts |

> Note: Unused cache `models--ACE-Music--acestep-v15-xl-turbo-diffusers` (13.2 GB from earlier prototyping) in global HuggingFace cache is no longer used by `acestep_pipeline.py`; official `ACE-Step-1.5` checkpoints live inside `ai-worker/ACE-Step-1.5/checkpoints/`.

---

## 5. Python AI Worker Modules & Performance Profile (`ai-worker/`)

### Core Infrastructure
1. **`main.py`**
   - Injects OS certificates via `truststore.inject_into_ssl()`, disables `HF_HUB_DISABLE_XET=1` for reliable Windows HF downloads, sets `COQUI_TOS_AGREED=1` and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`.
   - Manages FastAPI `lifespan` (background CPU voice warm-start + clean `vram_manager.unload_all()` on exit) and hosts core utility endpoints: `/health`, `/decode-image` (HEIC/HEIF/AVIF/TIFF/WebP/PNG/JPG via `pillow_heif` + EXIF auto-orient), `/abort`, and `/analyze-media` (PDF via `pypdf`, images, audio, and video inspection via OpenCV/soundfile).
2. **`vram_manager.py`**
   - Coordinates exclusive GPU residency across 6 registered subsystems (`gan_tools`, `pipeline_manager`, `voice_pipeline`, `music_pipeline`, `acestep_pipeline`, `video_pipeline`).
   - Enforces a strict lock hierarchy (`vram_manager.gpu_lock -> subsystem._lock -> vram_manager._registry_lock`) to prevent deadlocks, invoking registered `unload()` hooks, `gc.collect()`, `torch.cuda.empty_cache()`, and `torch.cuda.ipc_collect()` before switching heavy models.
3. **`abort_manager.py`**
   - Thread-safe cancellation token registry supporting `callback_on_step_end` interruption mid-diffusion (`/abort`).
4. **`image_utils.py`**
   - Base64 image decoding/encoding with `ImageOps.exif_transpose()` and `pillow_heif.register_heif_opener()`.

### Photo Synthesis, Blending & GAN Restoration
5. **`pipeline_manager.py`** & **`routes_blend.py`**
   - Manages Stable Diffusion 1.5 Inpainting (`AutoPipelineForInpainting`) and Img2Img (`AutoPipelineForImage2Image`) using `DPMSolverMultistepScheduler` (`use_karras_sigmas=True`).
   - **Performance**: Unloads competing pipelines via `VRAMManager`, runs at FP16 (`cuda`) with `enable_attention_slicing()` + `enable_vae_slicing()`, crops inference windows to 512–576 px multiples of 8 (preventing PCIe shared-RAM spill on 6 GB VRAM), and falls back cleanly on CPU (`float32`) or `MOCK_INPAINT=1` OpenCV/PIL mode.
6. **`compositor.py`**
   - Pure NumPy/SciPy/OpenCV geometry & blending engine: context crop bounding box (`padding_ratio >= 0.45`, min 128 px), Euclidean Distance Transform inward mask feathering (`distance_transform_edt`), CIE LAB skin/lighting transfer (`harmonize_stamp_color`), multi-scale Gaussian/Laplacian pyramid seamless compositing (`multiband_laplacian_blend`), and strict pixel preservation (`enforce_mask_preservation`) outside `mask == 0`.
7. **`gan_tools.py`**
   - **`SimpleLama` Magic Eraser**: Promptless feed-forward inpainting (`~100 ms` on GPU for standard crops); `INPAINT_TELEA` fallback in mock mode.
   - **`RealESRGAN_x4plus` 4× Upscaler**: Tiled RRDBNet inference (`tile=512, tile_pad=10, half=cuda`); `~200 ms` on GPU per `512×512` patch.
   - **`GFPGANv1.4` Face Detailer**: Uses OpenCV Haar cascade (`haarcascade_frontalface_default.xml`) inside masked regions (`>= 30%` overlap), deliberately leaving unmasked background faces untouched. Also combines LaMa edge-band smoothing + GFPGAN + LAB harmonization inside `/gan-refine-blend`.

### Video Director & Dialogue Synthesis
8. **`video_pipeline.py`** & **`routes_video.py`**
   - Loads cached **AnimateDiff-Lightning** (`EulerDiscreteScheduler`, `trailing` timesteps) or **AnimateDiff v1.5.3** (`DDIMScheduler`) over `Realistic_Vision_V5.1_noVAE`, with `enable_attention_slicing()`, `enable_vae_slicing()`, `enable_vae_tiling()`, optional safe `torch.compile` (`inductor` / `aot_eager`), and dynamic keyframe batching (`compute_keyframe_batch_size` based on free VRAM).
   - **Resilient Local Fallback**: When full AnimateDiff adapters are absent locally, automatically switches to **SD 1.5 Cinematic Motion**, synthesizing keyframes via Txt2Img/Img2Img + smooth pan/zoom/evolution frames (`_render_cinematic_sequence`), delivering guaranteed local generation without network blocking.
   - Streams progressive first-frame previews (`/video-preview/{request_id}`), renders MP4 (`imageio_ffmpeg` + `moviepy`), handles multi-scene assembly (`/concatenate-videos`) with dissolve/crossfade/hard-cut transitions, and mixes multi-character TTS dialogue + ambient SFX + background music normalized to **`MASTER_PEAK_LINEAR = 0.90`** (`-0.915 dBFS` headroom before AAC encoding).

### Heavy-Weight Voice Cloning & Neural TTS
9. **`voice_pipeline.py`** & **`routes_voice.py`**
   - **Dataset Ingestion**: Accepts WAV/FLAC/OGG/MP3/M4A/AAC/OPUS/WEBM via `soundfile` + `librosa` (`22050 Hz` mono) and joins unlimited multi-clip uploads. Quality telemetry (`/quality-guide`) analyzes active speech seconds, SNR dB, silence ratio, clipping percentage, and suggests epoch/LR schedules.
   - **Full-Audio Heavy-Weight Cloning (`train_voice_model`)**:
     - Instead of truncating at 30 seconds, scans **the entire base audio dataset** in 6-second voiced windows (`hop = 4.0 s`, up to 96 active RMS/non-clipping windows).
     - Optimizes both speaker conditioning tensors (`gpt_cond_latent`, `speaker_embedding`) **and** a real PyTorch residual neural adapter (`_SpeakerAdapterNet`: 2-hidden-layer MLP + LayerNorm + GELU + learnable tanh gates over 512-dim speaker embedding & 1024-dim GPT conditioning latents) using `AdamW`, `CosineAnnealingLR`, gradient clipping (`1.0`), and strict monotonic backtracking line-search rollback.
     - Automatically tracks & prunes suboptimal intermediate epoch candidates, saving a **~21.4 MB heavy-weight `.cond.pt` checkpoint** containing `adapter_state_dict`, `gpt_cond_latent`, `speaker_embedding`, and up to 32 multi-window conditioning banks (`gpt_cond_bank`, `spk_emb_bank`).
   - **Evaluation, Approval & Pruning**: `/voice-evaluate` synthesizes an A/B probe (`temperature=0.65, top_p=0.85, repetition_penalty=2.5`) and computes real cosine similarity on CPU via `Resemblyzer` (plus acoustic envelope features). Users audition A vs B and either click **Accept & Keep Best** (`/voice-profiles/{id}/approve`) or **Prune Crappy** (`/voice-profiles/prune`) to remove unapproved lightweight (`< 500 KB`) or low-similarity (`< 72%`) weights.

### Studio Music & SFX Engines
10. **`acestep_pipeline.py`** & **`routes_music_sfx.py`**
    - **Architecture**: Combines the 2B `acestep-v15-sft` (preferred) / `acestep-v15-turbo` DiT handler (`bfloat16` CUDA, `offload_to_cpu=True`, `offload_dit_to_cpu=True`) with the **`acestep-5Hz-lm-1.7B`** semantic LM planner (`offload_to_cpu=True`), plus a CPU-safe `ResidualFSQ.__init__` patch for `transformers 5.24.1` compatibility and `low_cpu_mem_usage=False` loader fix.
    - **How It Performs on 6 GB VRAM**: Offloading keeps active VRAM under ~5.0 GB while generating true 48 kHz polyphonic stereo music with vocals & chord structure (`Audio 0 BEFORE Peak ≈ 0.19–0.44`, `spectral_flatness ≈ 0.003–0.025`, `chroma_std ≈ 0.25–0.28`, versus pure DiT-only noise `0.0036` / `flatness 0.5`). Diffusion itself completes 24 Euler steps in **~7–8 seconds**, while CPU<->CUDA weight transfers take ~60–80s per pass; async background job polling (`/generate-song` + `/song-status/{job_id}`) prevents UI/HTTP timeouts.
    - **Stems & Vocal Conditioning**: Produces master mix plus separate **Pure Instrumental** and **Karaoke Backing** stems (`instrumental_b64`, `karaoke_b64`), and extracts the highest-RMS 12-second peak-normalized clip from any selected voice profile so long/noisy phone recordings don't degrade music diffusion.
11. **`music_pipeline.py`**
    - Legacy **`facebook/musicgen-small`** (`MusicgenForConditionalGeneration`) engine (32 kHz stereo, 50 codec steps/s) with sequential 6 GB handoff to `voice_pipeline`, multi-chunk sliding-window continuation, and a rich polyphonic DSP + formant vowel synth fallback when `MOCK_INPAINT=1` or offline.
12. **`sfx_generator.py`**
    - Procedural 24 kHz DSP synthesizer generating and caching (`sfx_cache/`) 10 loopable/event effects (`rain`, `birds`, `dog_barking`, `cat_meowing`, `ocean_waves`, `city_traffic`, `forest_ambience`, `wind`, `thunder`, `campfire_crackling`) via IIR resonators, $1/f^{\alpha}$ noise shaping, Butterworth filters, and `-1.0 dBFS` peak normalization, plus custom prompt synthesis (`/generate-sfx`).

---

## 6. Express TypeScript BFF & Ollama Intelligence (`server/src/`)

| Module | Purpose & Key Responsibilities |
|---|---|
| `index.ts` | Loads `.env`, resolves `frontend/dist`, prints runtime configuration, starts Express on `PORT` (`3001`) |
| `app.ts` | Mounts CORS, JSON body parser (`50mb` default), `/api/health`, `/api/decode-image`, `/api/abort`, `/api/analyze-media`, modular routers, static SPA fallback (`frontend/dist`), and error middleware |
| `workerProxy.ts` | Routes **all** live `:8000` worker HTTP requests (`GET`, `POST`, `PUT`, `DELETE`) through `requestViaNodeHttp` (`agent: false`, `Connection: close`) to eliminate Node `undici` keep-alive socket resets while the Python worker swaps multi-GB weights |
| `paramValidation.ts` | Strict input validators (`parseStrictBoolean`, `parseStrictFiniteNumber`) rejecting JS truthy string bugs (`"false" -> true`), booleans-as-numbers, `NaN`, and `Infinity` |
| `routes/blendRoutes.ts` | `/api/enhance-prompt`, `/api/stamp-blend-assist`, `/api/gan-refine-blend`, `/api/inpaint`, `/api/synthesize-blend`, `/api/lama-erase`, `/api/esrgan-upscale`, `/api/gfpgan-face` |
| `routes/videoRoutes.ts` | `/api/plan-scenes`, `/api/generate-video`, `/api/video-preview/:requestId`, `/api/concatenate-videos`, `/api/generate-sfx`, `/api/enhance-scene-dialogue`, `/api/synthesize-scene-audio` |
| `routes/voiceRoutes.ts` | `/api/suggest-voice-modulation`, CRUD `/api/voice-profiles`, `/api/tts-generate`, `/api/podcast-script`, `/api/podcast-audio`, `/api/voice-train`, `/api/voice-train-status/:profileId`, `/api/voice-evaluate`, `/audio`, `/quality-guide`, `/approve`, `/prune`, `/api/enhance-voice-dataset-prompt` |
| `routes/musicSfxRoutes.ts` | `/api/sfx-list`, `/api/sfx/:id`, `/api/music-plan`, `/api/music-generate`, `/api/music-status/:jobId`, `/api/acestep-status`, `/api/generate-song`, `/api/song-status/:jobId`, `/api/optimize-chords`, `/api/suggest-chords` |
| `ollamaClient.ts` | Photo inpainting/whole-edit/blend prompt optimization (`sanitizeNegativePrompt`, coverage-aware presets), storyboard planning, podcast scripting, scene dialogue enhancement, voice modulation |
| `ollamaBlendClient.ts` | Specialized VFX stamp-blend assistant enforcing `exact_blend` (`strength=0.0`) whenever faces or identity preservation cues are detected |
| `ollamaMusicClient.ts` | Music Producer LLM for `music-plan` (`auto`, `manual`, `hybrid` modes) |
| `ollamaChordClient.ts` | Full-field Song Auto-Populator (`/api/optimize-chords`): outputs 18 fields (`title`, `optimizedChords`, `suggestedScale`, `songStructure`, `riffIdeas`, `riffDirections`, `instrumentPrompt`, `vocalStyle`, `lyrics`, `recommendedBpm`, `recommendedGenre`, `recommendedDurationSec`, `recommendedSteps`, `recommendedShift`, `recommendedGuidance`) guaranteeing populated non-empty defaults |
| `ollamaVoiceDatasetClient.ts` | Translates plain-English recording descriptions into recommended XTTS `epochs`, `learning_rate`, speaker traits, and stability advice |

---

## 7. React + Tailwind v4 Frontend (`frontend/src/`) & Desktop Launcher (`launcher/`)

| File | Responsibility |
|---|---|
| `main.tsx` | React 19 entry point mounting `App` and importing `index.css` (Tailwind v4 + dark matte violet theme) |
| `App.tsx` | Master state controller for `photo \| video \| voice` tabs, layers, stamps, source/target canvases, and API pipelines |
| `types.ts` | Shared TypeScript interfaces for requests, responses, layers, scenes, stamps, voice profiles, chords, and ACE-Step stems |
| `utils/sampleImages.ts` | Built-in procedural/starter Studio & Courtyard scenes for zero-setup experimentation |
| `SplashScreen.tsx` | Animated full-screen brand overlay displaying `/nays-logo.png` with purple halo (`Enter Studio`) |
| `TopBar.tsx` | Studio mode switcher (`Photo` \| `Video` \| `Voice`), health indicators (Ollama / GPU VRAM), sample loaders, Export PNG |
| `ToolBar.tsx` | Regional Brush, Eraser, Lasso, Rectangle, Ellipse, Stamp Copy/Place controls, brush sizing, invert/clear mask |
| `CanvasWorkspace.tsx` | Multi-canvas interactive workspace supporting zoom/pan, mask overlay, stamp corner resize/rotation handles, Before/After compare slider, and Target/Copy-Source toggle |
| `LayerPanel.tsx` | Non-destructive edit stack visibility toggles, layer deletion, flatten, and Reset Edits |
| `PromptPanel.tsx` | Auto/Manual GPU parameter panel, Ollama `Enhance Prompt`, Blend Presets (`exact_blend`..`creative_transform`), LaMa/ESRGAN/GFPGAN action triggers, and **GAN Refine Blend** badge |
| `VideoStoryboard.tsx` | Multi-scene storyboard planner (Llama 3.2), reference file uploader (PDF/image/audio/video), per-scene generation & progressive preview, character voice slots, dialogue enhancement & per-line audio test, SFX mixer, and Final MP4 assembly |
| `VoiceStudio.tsx` | Unified Voice container hosting Quick TTS, Multi-Speaker Podcast script + audio generator, `VoiceTrainingPanel`, `SoundLibraryPanel`, and `MusicStudioPanel` |
| `VoiceTrainingPanel.tsx` | Multi-file/folder raw dataset uploader, Llama 3.2 training guide, SNR/clipping diagnostics, epoch loss telemetry chart, A/B Cosine Sanity Test, **Accept & Keep Best** approval button, and **Prune Crappy** cleanup |
| `MicRecorder.tsx` | Browser MediaRecorder & multi-format drag-and-drop file/folder picker |
| `SoundLibraryPanel.tsx` | Preview & download built-in procedural SFX or synthesize custom SFX clips and send to Video Storyboard |
| `MusicStudioPanel.tsx` | ACE-Step 1.5 + MusicGen studio with Llama 3.2 full-field auto-populate, interactive Chord Progression chips, Song Structure, Riff Plan, Steps/Shift/Guidance sliders, cloned voice singing conditioning, master + separate **Instrumental** & **Karaoke** stem players/downloads |
| `launcher/NaysImaginationsLauncher.cs` | Native Windows WinForms executable (`Nay's Imaginations.exe`) resolving project root, starting hidden `uvicorn` (`:8000`) & `node dist/index.js` (`:3001`), polling health, showing live Ollama/GPU status, offering **Open in Desktop App** (Edge/Chrome `--app=`) or **Open in Browser**, and terminating owned child processes cleanly on exit |

---

## 8. Logo Usage, Branding & Design Tokens

The visual identity uses a dark matte violet studio palette (`#09070f`, `#110d1b`, `#181228`, violet `#8b5cf6` / fuchsia highlights) styled in `frontend/src/index.css`:

- **Source Assets**:
  - `launcher/nays-logo-original.png`: Master high-resolution logo asset.
  - `frontend/public/nays-logo.png`: Web distribution logo loaded at `/nays-logo.png`.
  - `launcher/nays-logo.ico`: Windows executable & taskbar icon compiled into `Nay's Imaginations.exe`.
- **Where It Appears**:
  1. **Browser Tab Favicon** (`frontend/index.html`): `<link rel="icon" type="image/png" href="/nays-logo.png" />`.
  2. **Intro Splash Screen** (`SplashScreen.tsx`): Centered `w-56 md:w-64` hero presentation inside a frosted purple-bordered card (`bg-[#110d1d]/75 backdrop-blur-md`) accented with CSS class `.logo-glow-hero` (tri-layer violet drop-shadow) over a radial halo. Clicking the TopBar logo re-opens the brand screen at any time.
  3. **Top Navigation Brand Pill** (`TopBar.tsx`): Compact `h-5` badge in the top-left header styled with `.logo-glow`.
  4. **Windows Desktop Launcher** (`launcher/NaysImaginationsLauncher.cs`): Embeds `nays-logo.png` and `nays-logo.ico` as .NET assembly manifest resources (`OpenEmbeddedOrFile`), paints a custom GDI+ ambient purple halo (`PathGradientBrush`) behind the `PictureBox` card, sets the WinForms window icon, and asserts `EmbeddedLogo == true` in `--self-test`.

---

## 9. Ollama (`llama3.2`) Dependencies & Fallback Design

- **Service Endpoint**: Local Ollama server at `OLLAMA_URL=http://127.0.0.1:11434` using `OLLAMA_MODEL=llama3.2` (`llama3.2:latest`), requested with `format: "json"` and `stream: false`.
- **Critical VRAM Safeguard (`keep_alive: 0`)**: Every Ollama call (`ollamaClient.ts`, `ollamaBlendClient.ts`, `ollamaMusicClient.ts`, `ollamaChordClient.ts`, `ollamaVoiceDatasetClient.ts`) explicitly sets **`keep_alive: 0`** in `/api/chat`. This forces Ollama to release its ~2 GB KV/model memory immediately after returning JSON so PyTorch/Diffusers/ACE-Step pipelines retain maximum CUDA VRAM on 6 GB GPUs.
- **Zero-Failure Heuristic Fallbacks**: If Ollama is offline or returns malformed JSON, **every single client** cleanly degrades to deterministic regex/diatonic rule-based fallbacks (`enhancedBy: "fallback"`) covering strength clamping (`exact_blend -> 0.0`, `whole_edit -> >=0.85` for creation cues), negative prompt sanitization (stripping negated positive nouns & `"no "` prefixes), chord progression generation, lyric scaffolding, and storyboard splitting.

---

## 10. GPU vs. CPU Dependencies & 6 GB VRAM Orchestration

### Running WITH NVIDIA CUDA GPU (Tested on RTX 3050 6 GB Laptop GPU, CUDA 12.4)
- **PyTorch Stack**: `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `torchaudio==2.6.0+cu124`.
- **Memory & Precision Strategies**:
  - **Exclusive GPU Residency**: Only **one** heavy GPU subsystem holds CUDA memory at a time via `vram_manager.free_other_pipelines(keep=...)`.
  - **ACE-Step 1.5**: Runs `bfloat16` with `offload_to_cpu=True` + `offload_dit_to_cpu=True` and tiled VAE decoding (`chunk_size=128, offload_wav_to_cpu=True`). Peaks around ~5.0–5.3 GB VRAM cleanly alongside 16 GB system RAM.
  - **SD 1.5 / AnimateDiff / MusicGen / XTTS v2**: Use `torch.float16` (`float32` for XTTS speaker embedding extraction on CPU before moving back to GPU to prevent `cuda:0 -> numpy` errors inside Coqui's internal librosa normalization), `enable_attention_slicing()`, `enable_vae_slicing()`, `enable_vae_tiling()`, and OOM-safe dynamic batch shrink (`compute_keyframe_batch_size` drops from 4 -> 2 -> 1 under `< 3500 MB` / `< 2000 MB` free VRAM).
  - **Real-ESRGAN / GFPGAN / LaMa**: `half=(device == "cuda")`, `RealESRGANer` tiled at `512×512`.

### Running WITHOUT a GPU (CPU-Only & CI/Mock Modes)
- Every subsystem checks `torch.cuda.is_available()` dynamically:
  - **Diffusers / GAN / Video**: Switches from `float16`/`bfloat16` to `torch.float32` on CPU (`RealESRGAN` disables half-precision). Functional for testing/low-res runs, though diffusion steps will be slower (10–30× slower per step vs RTX 3050 CUDA).
  - **Voice Pipeline (`voice_pipeline.py`)**: Can pre-warm Coqui `your_tts` on CPU when XTTS v2 is absent, and **Resemblyzer** speaker evaluation + **PyTorch `_SpeakerAdapterNet` optimization** run cleanly on CPU.
  - **Music / SFX / Blending**: `sfx_generator.py` and `compositor.py` (LAB harmonization + Laplacian pyramids) are pure CPU NumPy/SciPy/OpenCV and run in milliseconds without a GPU.
  - **Deterministic CI Mock Mode (`MOCK_INPAINT=1`)**: Enables fast, zero-checkpoint testing across all endpoints using OpenCV `INPAINT_TELEA` inpainting, PIL filters, procedural harmonic synths, and deterministic audio waveforms.

---

## 11. Parameter Tuning Reference Across All Studios

### A. Photo Inpainting & Stamp Blending (`routes_blend.py`, `PromptPanel.tsx`)
| Parameter | Default / Range | Tuning Guidance |
|---|---|---|
| `strength` | `0.85` (inpaint, `0.1–1.0`), `0.0` (exact blend, `0.0–0.85`) | **`0.0`** skips Img2Img diffusion for **100% identity preservation** (`exact_blend`); **`0.15–0.25`** harmonizes lighting (`natural_harmonize`); **`0.85–0.98`** creates/replaces subjects cleanly |
| `guidance_scale` | `7.5` (`1.0–20.0`) | `7.0–8.5` balances photorealism & prompt adherence |
| `steps` | `28` (inpaint), `24` (blend) (`8–60`) | `20–32` DPM++ Karras steps optimal for crisp texture |
| `feather_px` | `12` / `16` (`0–64`) | Inward EDT transition width; higher values soften hard polygon edges |
| `padding_ratio` | `0.35` (`0.1–1.0`, enforced `>=0.45` in crop) | Context margin around mask fed to SD UNet so shadows & perspective match |
| `color_match_strength` | `0.55` (`0.0–1.0`) | CIE LAB mean/std channel transfer weight from border ring onto stamp |
| `shadow_expand_px` | `6` (`0–40`) | Border ring dilation width around pasted stamps for contact shadow harmonization |
| `feather` / `run_gfpgan` / `run_lama_edge` | `12`, `true`, `true` | Controls `/gan-refine-blend` masked face detailing + LaMa edge polish |

### B. Video Director (`routes_video.py`, `VideoStoryboard.tsx`)
| Parameter | Default / Range | Tuning Guidance |
|---|---|---|
| `width × height` | `640×384` (`256–896` × `256–768`) | Safe 6 GB VRAM 16:9-like latent resolution |
| `duration_sec` / `fps` | `2.0s` (`>=1.0`), `8.0 fps` (`4–30`) | `num_frames` auto-derived (`max(8, round(duration * fps))`) |
| `steps` / `guidance_scale` | `26` (`10–50`), `7.5` (`1.0–15.0`) | Lightning adapter automatically tunes scheduler if installed |
| `fantasize` | `0.35` (`0.0–1.0`) | `0.0` = documentary realism -> `1.0` = stylized surreal keyframe drift |
| `motion_intensity` | `0.60` (`0.0–1.0`) | Scales camera travel, zoom/pan drift, and inter-keyframe evolution |
| `style_preset` | `"cinematic"` | Appends style/lighting vocabulary to visual generation |

### C. XTTS v2 Voice Cloning (`voice_pipeline.py`, `VoiceTrainingPanel.tsx`)
| Parameter | Default / Range | Tuning Guidance |
|---|---|---|
| `epochs` | `10` (recommended `14–25`, range `1–100`) | Higher (`20–25`) for short/noisy clips `<20s`; `14–18` for rich multi-minute datasets |
| `learning_rate` | `5e-4` (`0.0005` clean SNR `>=20 dB`, `0.0003` noisy) | Cosine-annealed down to `0.1 × lr` (`>=1e-6`), auto-decayed on re-train / Redo loops |
| `min_similarity` (Prune) | `0.72` / `72%` (`0–1` or `0–100` normalized) | Prunes unapproved models below 72% similarity or lightweight `<500 KB` checkpoints |
| Inference Decoding | `temp=0.65, top_p=0.85, rep_penalty=2.5` | Reduces slurring and maintains cleaner speaker prosody |

### D. ACE-Step 1.5 Music Studio (`acestep_pipeline.py`, `MusicStudioPanel.tsx`)
| Parameter | Default / Range | Tuning Guidance |
|---|---|---|
| `model` (Auto-selected) | `acestep-v15-sft` (fallback `acestep-v15-turbo`) | Uses `SFT` whenever downloaded; `Turbo` locks `steps=8` & `guidance_scale=1.0` |
| `quality` | `balanced` (`draft:16, balanced:24, high:32, ultra:45`) | Maps step presets for SFT (Turbo overrides to 8 steps) |
| `inference_steps` | `24` (`4–60`, SFT floor `16`) | `24–36` Euler steps gives clean harmonics + fast 7–10s diffusion pass |
| `guidance_scale` | `7.0` (`1.0–15.0`, SFT floor `3.5`) | `6.5–8.0` drives strong adherence to chords, instrumentation, and lyrics (with `use_adg=True`) |
| `shift` | `3.0` (`1.0–5.0`) | Diffusion flow-matching timestep shift (`3.0` optimal balance for 48 kHz structure) |
| `duration_sec` | `30s` (`1s` to unlimited; chunked `>600s`) | Single pass up to 600s; `>600s` stitches overlapping chunks with 2.0s crossfades |
| `thinking` / 5Hz LM CoT | `true` (`lm_cfg_scale=2.5`, CoT metas/caption/lang enabled) | Essential for coherent melody & harmony; disabling reduces raw peak level to ~0.003 noise |
| `include_stems` | `true` | Renders separate Pure Instrumental and Karaoke backing WAVs alongside the full song |

---

## 12. Installation & Local Setup

### Prerequisites
- **Node.js `>= 22`** & **`npm`**
- **Python `3.11`** (Windows/Linux; tested on `3.11`)
- **Ollama** installed and running (`ollama serve` with `ollama pull llama3.2`)
- *(Optional for GPU mode)* **NVIDIA GPU** (6 GB+ VRAM recommended) with **CUDA 12.4** drivers

### Step 1: Clone Repository & Configure Environment
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd generative-studio
cp .env.example .env
```

### Step 2: Install Node Dependencies (Root, Express Server, React Frontend)
```bash
npm run install:all
```

### Step 3: Set Up Python AI Worker Virtual Environment
```powershell
cd ai-worker
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install PyTorch (choose ONE):
# Option A — NVIDIA GPU (CUDA 12.4):
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# Option B — CPU Only:
# pip install torch torchvision torchaudio

# Install all AI Worker & test packages:
pip install -r requirements.txt
```

### Step 4: Install Official ACE-Step 1.5 Music Engine & Checkpoints (~9.4 GB + ~4.5 GB SFT)
```powershell
git clone https://github.com/ACE-Step/ACE-Step-1.5.git ai-worker/ACE-Step-1.5
pip install --no-deps -e ai-worker/ACE-Step-1.5

# Apply transformers 5.x compatibility patches (already documented in ai-worker/acestep_pipeline.py)
# Download official checkpoints into ai-worker/ACE-Step-1.5/checkpoints/:
python -c "from pathlib import Path; import sys; sys.path.insert(0, 'ai-worker/ACE-Step-1.5'); from acestep.model_downloader import download_main_model, download_submodel; cp=Path('ai-worker/ACE-Step-1.5/checkpoints'); download_main_model(cp); download_submodel('acestep-v15-sft', cp)"
```

### Step 5: Build & Launch
```powershell
# Production build (server tsc + frontend Vite bundle):
npm run build

# Start all development servers (AI Worker :8000, Express BFF :3001, Vite :5173):
.\start-dev.ps1
```
Or double-click **`Nay's Imaginations.exe`** (compiled from `launcher/NaysImaginationsLauncher.cs`) for one-click standalone Desktop App launch.

---

## 13. Verification & Testing Architecture

The codebase contains a multi-layer automated test suite spanning unit, integration, API boundary, cross-feature pairwise, live GPU/UI E2E, and LLM-as-Judge checks:

- **Express BFF Tests (`server/tests/`)**: **40/40 tests** (`npm --prefix server run test:logged`) validating route schemas, Ollama offline fallbacks, strict coercion (`parseStrictBoolean`/`parseStrictFiniteNumber`), and `node:http` proxy resilience.
- **Python AI Worker Tests (`ai-worker/tests/`)**: **68/68 pytest tests** covering LAB/Laplacian compositing, mask boundary preservation, `VRAMManager` locking invariants, XTTS training/pruning, AnimateDiff keyframe batching, and ACE-Step/DSP spectral metrics (`spectral_flatness < 0.05`, `chroma_std > 0.09`, `-1.0 dBFS` peak headroom).
- **4-Tier Live E2E & Playwright Suite (`e2e_tests/`)**:
  - `test_self_check.py`: Offline schema, fixture, and marker self-audit (**18/18**).
  - `test_tier1_features.py`: Isolated feature checks across F1–F12.
  - `test_tier2_boundaries.py`: Boundary value & negative security tests (**60/60**, including path traversal rejection on `profileId`).
  - `test_tier3_pairwise.py`: Cross-feature pipelines (**14/14**, e.g. Cloned Voice -> ACE-Step Song, Photo Inpaint -> Video Reference -> Dialogue Assembly).
  - `test_tier4_scenarios.py`: Full multi-studio scenarios + 6 GB VRAM hot-swapping + Edge/Chrome Playwright UI gate (`E2E_STRICT_LIVE=1`).

Run test suites:
```bash
npm --prefix server run test:logged
ai-worker/.venv/Scripts/python.exe -m pytest ai-worker/tests -q
ai-worker/.venv/Scripts/python.exe -m pytest e2e_tests/test_self_check.py -q
```

---

## 14. Pushing Safely to GitHub (Recruiter-Ready Guide)

Because earlier local commits tracked large model binaries (`ai-worker/weights/animatediff-lightning/diffusion_pytorch_model.safetensors` at **865 MB**, `GFPGANv1.4.pth` at **332 MB**, and `detection_Resnet50_Final.pth` at **104 MB**) which exceed GitHub's strict **100 MB per-file limit**, push using a **clean orphan `main` branch** (this leaves all local models on disk untouched so your local studio continues running identically, while pushing a clean, fast source-only tree to GitHub):

```bash
# 1. Create a fresh orphan branch (no >100 MB binary history, keeps all local files on disk)
git checkout --orphan main

# 2. Clear cached index entries & re-add respecting the updated .gitignore
git rm -rf --cached .
git add .

# 3. Verify no large model weights (>50 MB) or voice WAVs are staged
git status

# 4. Commit cleanly
git commit -m "feat: Nay's Imaginations - local multimodal generative AI studio"

# 5. Add your GitHub repo remote and push
git remote add origin https://github.com/<YOUR-USERNAME>/nays-imaginations-studio.git
git push -u origin main

# 6. Optional: switch back to master locally when developing
git checkout master
```

### Suggested Resume Bullet Points
- Architected **Nay's Imaginations**, a full-stack local multimodal generative AI workstation (**React 19, TypeScript/Express BFF, Python FastAPI, C# WinForms Launcher**) orchestrating **10+ diffusion, GAN, LLM, TTS, and audio models** concurrently inside a **6 GB VRAM envelope**.
- Engineered `VRAMManager` with deadlock-safe lock ordering, CPU offloading, and `llama3.2` `keep_alive: 0` eviction—preventing OOM crashes while achieving real-time **ACE-Step 1.5 SFT (`48 kHz`)**, **SD 1.5 Inpainting**, **AnimateDiff Video**, **LaMa/Real-ESRGAN/GFPGAN**, and **XTTS v2** voice cloning.
- Built a custom PyTorch residual **`_SpeakerAdapterNet`** fine-tuning pipeline over RMS/clipping-filtered full-dataset voice windows (**~21 MB `.cond.pt` weights**), paired with Resemblyzer A/B evaluation and automated model pruning/approval APIs.
- Designed a **108+ unit test** and **4-tier live GPU + Playwright E2E** verification suite achieving strict mathematical pixel preservation, spectral audio bounds, and zero `undici` keep-alive proxy timeouts.
