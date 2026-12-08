# Nay's Imaginations — beginner Windows installer

This is a **drop-in installer add-on** for the public `MultiModal-AI-Generative-Studio` repository. It does not contain the full application source.

## Install

1. Download the repository ZIP from GitHub and extract it to a normal folder (not inside `Program Files`).
2. Extract these installer files into the repository's root folder — the same folder containing `package.json`, `.env.example`, `start-dev.ps1` and `ai-worker`.
3. Double-click `INSTALL.bat`.
4. Select the feature packs you need and click **Install Selected**.
5. When setup is complete, double-click `RUN-STUDIO.bat` to start the development services.

## What the wizard installs

- Python 3.11 (asks before installing with Windows Package Manager if missing).
- Node.js LTS 22+ and npm (asks before installing/upgrading if needed).
- A dedicated `ai-worker/.venv` Python environment.
- The matching PyTorch 2.6.0 / torchvision 0.21.0 / torchaudio 2.6.0 CUDA 12.4 or CPU wheels.
- The project's core worker runtime, then selected optional feature dependency groups.
- Server and frontend npm dependencies, followed by the repository's production build.
- `.env` copied from `.env.example` only if `.env` does not already exist.
- Optional developer test packages and Playwright Chromium.
- Optional Ollama installation. If Ollama is missing, the wizard asks before installing the official Windows package. It separately asks before pulling `llama3.2`.

## Feature selection

- **Photo Studio**: Diffusers, image formats, LaMa, Real-ESRGAN, GFPGAN and related image dependencies.
- **Video Director**: Diffusers/Transformers plus MoviePy and FFmpeg-compatible imageio packages.
- **Voice & Audio**: Transformers, Coqui TTS, Resemblyzer, edge-tts, audio DSP packages and the official ACE-Step 1.5 Python package.
- **ACE-Step model weights**: optional additional large download (the repository describes approximately 14 GB for the main/submodel bundle). The source code alone is not the model checkpoint.

The wizard always installs a **minimum worker runtime** (including NumPy, OpenCV, SciPy, librosa and soundfile) because the current `ai-worker/main.py` imports shared image/audio modules at startup. Selecting feature packs controls the additional feature libraries; it does not refactor the original application to hide unselected tabs. The original UI still displays all studio tabs, and an unselected feature may report a missing optional dependency until its pack is installed. Re-run the wizard and select the missing pack to add it later.

## Important architecture notes

- Python packages are installed inside `ai-worker/.venv`, matching the repository's `package.json` scripts and `start-dev.ps1`.
- Node packages remain in `server/node_modules` and `frontend/node_modules`. A Python virtual environment cannot contain Node.js/npm dependencies.
- Ollama is a separate Windows application/service, not a Python library, so it is installed outside the venv only after user approval.
- Generative model weights are separate from Python packages and can be several GB. Most image/video/voice models download on first use. ACE-Step checkpoint download is offered separately because it is especially large.
- The app's Python code sets `COQUI_TOS_AGREED=1` for its Coqui voice workflow. Review Coqui XTTS model terms before enabling Voice & Audio and using that capability.

## Hardware and software

The repository documents Python 3.11, Node.js 22+, and an NVIDIA CUDA 12.4 setup tested against an RTX 3050 Laptop GPU with 6 GB VRAM and 16 GB system RAM. This is not a guarantee that every feature will be usable on that hardware; video and music workloads can still be slow or memory constrained. CPU mode is supported by the installer but generative inference may be much slower.

Ollama's official Windows documentation currently lists Windows 10 22H2 or newer and explains that the desktop app runs locally and exposes its API on `http://localhost:11434`: https://github.com/ollama/ollama/blob/main/docs/windows.mdx

## Verification and logs

The wizard:

- Checks imports for the AI worker core (`import main`).
- Checks imports for the feature packages selected.
- Runs `npm run build` for the server and frontend.
- Saves a timestamped `installer-YYYYMMDD-HHMMSS.log` file in the repository root.
- Writes `.nays-install.json` with the options selected.

This checks dependencies and buildability. It does **not** prove every live model can generate media; actual inference requires model weights, a compatible GPU/driver or patience with CPU inference, and a feature-by-feature real generation test.

## Safety

The script does not delete an existing venv, overwrite `.env`, or remove project files. It downloads third-party packages from PyPI/PyTorch and official project sources. Windows may show normal package-manager or installer approval prompts. Keep this installer in the repository root and inspect the PowerShell script before running it if you want to audit its actions.
