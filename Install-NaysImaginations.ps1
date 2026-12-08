# Nay's Imaginations - beginner installation wizard
# Place this file in the repository root and double-click INSTALL.bat.
# Installs Python packages into ai-worker\.venv. Node dependencies remain in
# server/frontend node_modules as required by the repository architecture.

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

try {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
} catch {
    Write-Error "Windows Forms could not be loaded. Run this on Windows PowerShell 5.1 or later."
    exit 1
}

$script:Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$script:LogPath = $null
$script:LogWriter = $null
$script:TxtLog = $null
$script:Form = $null
$script:Progress = $null
$script:BtnInstall = $null
$script:TxtStatus = $null
$script:OllamaEnabled = $false
$script:FeatureImage = $false
$script:FeatureVideo = $false
$script:FeatureAudio = $false
$script:DownloadAceWeights = $false
$script:UseCuda = $false
$script:InstallTests = $false

function Add-Log {
    param([Parameter(Mandatory=$true)][string]$Message)
    $stamp = (Get-Date).ToString('HH:mm:ss')
    $line = "[$stamp] $Message"
    if ($script:LogWriter) {
        $script:LogWriter.WriteLine($line)
        $script:LogWriter.Flush()
    }
    if ($script:TxtLog) {
        $script:TxtLog.AppendText($line + [Environment]::NewLine)
        $script:TxtLog.SelectionStart = $script:TxtLog.TextLength
        $script:TxtLog.ScrollToCaret()
        [System.Windows.Forms.Application]::DoEvents()
    }
}

function Show-Notice {
    param(
        [string]$Message,
        [string]$Title = "Nay's Imaginations Installer",
        [System.Windows.Forms.MessageBoxButtons]$Buttons = [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]$Icon = [System.Windows.Forms.MessageBoxIcon]::Information
    )
    return [System.Windows.Forms.MessageBox]::Show($script:Form, $Message, $Title, $Buttons, $Icon)
}

function Refresh-ProcessPath {
    $machinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = @($machinePath, $userPath) -join ';'
}

function Quote-ProcessArgument {
    param([string]$Value)
    if ($null -eq $Value) { return '""' }
    # Windows command-line quoting for ProcessStartInfo.Arguments.
    $escaped = $Value -replace '(\\*)"', '$1$1\"'
    if ($escaped -match '[\s"]') {
        $escaped = $escaped -replace '(\\*)$', '$1$1'
        return '"' + $escaped + '"'
    }
    return $escaped
}

function Invoke-External {
    param(
        [Parameter(Mandatory=$true)][string]$FilePath,
        [Parameter(Mandatory=$true)][string[]]$Arguments,
        [Parameter(Mandatory=$true)][string]$WorkingDirectory,
        [Parameter(Mandatory=$true)][string]$DisplayName,
        [switch]$AllowNonZero
    )
    Add-Log "Starting: $DisplayName"
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = (($Arguments | ForEach-Object { Quote-ProcessArgument ([string]$_) }) -join ' ')
    $psi.WorkingDirectory = $WorkingDirectory
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    if (-not $proc.Start()) { throw "Could not start $DisplayName." }
    $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
    $stderrTask = $proc.StandardError.ReadToEndAsync()
    while (-not $proc.HasExited) {
        [System.Windows.Forms.Application]::DoEvents()
        Start-Sleep -Milliseconds 150
    }
    $proc.WaitForExit()
    $stdout = $stdoutTask.Result
    $stderr = $stderrTask.Result
    if (-not [string]::IsNullOrWhiteSpace($stdout)) {
        foreach ($outLine in ($stdout -split "`r?`n")) {
            if (-not [string]::IsNullOrWhiteSpace($outLine)) { Add-Log $outLine }
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($stderr)) {
        foreach ($errLine in ($stderr -split "`r?`n")) {
            if (-not [string]::IsNullOrWhiteSpace($errLine)) { Add-Log "[stderr] $errLine" }
        }
    }
    $exitCode = $proc.ExitCode
    $proc.Dispose()
    if (($exitCode -ne 0) -and (-not $AllowNonZero)) {
        throw "$DisplayName failed with exit code $exitCode. See the installer log."
    }
    Add-Log "Finished: $DisplayName (exit code $exitCode)"
}

function Find-Python311 {
    Refresh-ProcessPath
    $pyLauncher = Get-Command 'py.exe' -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        try {
            $candidate = (& $pyLauncher.Source -3.11 -c 'import sys; print(sys.executable)' 2>$null | Select-Object -Last 1)
            if ($candidate) {
                $candidate = $candidate.ToString().Trim()
                if (Test-Path $candidate) { return $candidate }
            }
        } catch { }
    }
    $pythonCommand = Get-Command 'python.exe' -ErrorAction SilentlyContinue
    if ($pythonCommand) {
        try {
            $version = (& $pythonCommand.Source --version 2>&1 | Out-String).Trim()
            if ($version -match 'Python\s+3\.11\.') {
                $candidate = (& $pythonCommand.Source -c 'import sys; print(sys.executable)' 2>$null | Select-Object -Last 1)
                if ($candidate -and (Test-Path $candidate.ToString().Trim())) { return $candidate.ToString().Trim() }
            }
        } catch { }
    }
    return $null
}

function Get-NodeMajor {
    Refresh-ProcessPath
    $nodeCommand = Get-Command 'node.exe' -ErrorAction SilentlyContinue
    if (-not $nodeCommand) { return -1 }
    try {
        $version = (& $nodeCommand.Source --version 2>&1 | Out-String).Trim()
        if ($version -match '^v?(\d+)\.') { return [int]$Matches[1] }
    } catch { }
    return -1
}

function Ensure-Winget {
    Refresh-ProcessPath
    $wingetCommand = Get-Command 'winget.exe' -ErrorAction SilentlyContinue
    if (-not $wingetCommand) {
        throw "Windows Package Manager (winget) was not found. Install or update 'App Installer' from Microsoft Store, then run this installer again."
    }
    return $wingetCommand.Source
}

function Install-WingetPackage {
    param([string]$PackageId, [string]$FriendlyName)
    $answer = Show-Notice -Message "$FriendlyName is missing or does not meet the required version. Install/upgrade it using Windows Package Manager now?`r`n`r`nWindows may ask for permission. No project files will be deleted." -Title 'Install prerequisite?' -Buttons YesNo -Icon Question
    if ($answer -ne [System.Windows.Forms.DialogResult]::Yes) {
        throw "Installation cancelled because $FriendlyName is required."
    }
    $winget = Ensure-Winget
    Invoke-External -FilePath $winget -Arguments @('install', '--id', $PackageId, '--exact', '--accept-package-agreements', '--accept-source-agreements') -WorkingDirectory $script:Root -DisplayName "Install $FriendlyName via winget"
    Refresh-ProcessPath
}

function Ensure-SystemPrerequisites {
    if (-not [Environment]::Is64BitOperatingSystem) {
        throw 'This installer requires 64-bit Windows.'
    }
    $python = Find-Python311
    if (-not $python) {
        Install-WingetPackage -PackageId 'Python.Python.3.11' -FriendlyName 'Python 3.11'
        $python = Find-Python311
    }
    if (-not $python) { throw 'Python 3.11 was not detected after installation. Close this window, open a new one, and run INSTALL.bat again.' }

    $nodeMajor = Get-NodeMajor
    if ($nodeMajor -lt 22) {
        if ($nodeMajor -ge 0) {
            $answer = Show-Notice -Message "Node.js $nodeMajor is installed, but this project requires Node.js 22 or newer. Upgrade the Node.js LTS package now?" -Title 'Upgrade Node.js?' -Buttons YesNo -Icon Question
            if ($answer -ne [System.Windows.Forms.DialogResult]::Yes) { throw 'Node.js 22+ is required.' }
            $winget = Ensure-Winget
            Invoke-External -FilePath $winget -Arguments @('upgrade', '--id', 'OpenJS.NodeJS.LTS', '--exact', '--accept-package-agreements', '--accept-source-agreements') -WorkingDirectory $script:Root -DisplayName 'Upgrade Node.js LTS'
        } else {
            Install-WingetPackage -PackageId 'OpenJS.NodeJS.LTS' -FriendlyName 'Node.js LTS (22 or newer)'
        }
        Refresh-ProcessPath
        $nodeMajor = Get-NodeMajor
    }
    if ($nodeMajor -lt 22) { throw 'Node.js 22 or newer was not detected after installation. Restart Windows or install Node.js LTS manually, then rerun this installer.' }

    $npmCommand = Get-Command 'npm.cmd' -ErrorAction SilentlyContinue
    if (-not $npmCommand) { throw 'npm was not found. Reinstall Node.js LTS and ensure npm is added to PATH.' }
    $cmdExe = Join-Path $env:SystemRoot 'System32\cmd.exe'

    Add-Log "Detected Python: $python"
    Add-Log "Detected Node.js major version: $nodeMajor"
    Add-Log "Detected npm: $($npmCommand.Source)"
    return [pscustomobject]@{ Python = $python; Cmd = $cmdExe }
}

function Get-OllamaExecutable {
    Refresh-ProcessPath
    $cmd = Get-Command 'ollama.exe' -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidate = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (Test-Path $candidate) { return $candidate }
    return $null
}

function Test-OllamaApi {
    try {
        $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3 -ErrorAction Stop
        return $true
    } catch { return $false }
}

function Setup-Ollama {
    if (-not $script:OllamaEnabled) {
        Add-Log 'Ollama setup skipped by user selection.'
        return
    }
    $ollamaExe = Get-OllamaExecutable
    if (-not $ollamaExe) {
        $answer = Show-Notice -Message "Ollama is not installed.`r`n`r`nInstall the official Ollama Windows application now? The installer runs per-user and needs additional disk space for the application and model. The model is downloaded in a separate step." -Title 'Ollama is missing' -Buttons YesNo -Icon Question
        if ($answer -ne [System.Windows.Forms.DialogResult]::Yes) {
            Add-Log 'User declined Ollama installation. The application can use its documented deterministic prompt fallbacks.'
            return
        }
        Add-Log 'Downloading the official Ollama Windows installation script from ollama.com.'
        $officialScript = Join-Path $env:TEMP 'NaysImaginations-OllamaInstall.ps1'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri 'https://ollama.com/install.ps1' -OutFile $officialScript -UseBasicParsing
        Invoke-External -FilePath (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe') -Arguments @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $officialScript) -WorkingDirectory $env:TEMP -DisplayName 'Run official Ollama installer'
        Start-Sleep -Seconds 3
        Refresh-ProcessPath
        $ollamaExe = Get-OllamaExecutable
        if (-not $ollamaExe) {
            Add-Log 'Ollama installation was started but its CLI was not found yet. You can install it manually from https://ollama.com/download/windows.'
            return
        }
    } else {
        Add-Log "Ollama already installed at: $ollamaExe"
    }

    if (-not (Test-OllamaApi)) {
        Add-Log 'Ollama API is not responding. Starting ollama serve in the background.'
        try { Start-Process -FilePath $ollamaExe -ArgumentList 'serve' -WindowStyle Hidden | Out-Null } catch { Add-Log "Could not start Ollama automatically: $($_.Exception.Message)" }
        $ready = $false
        for ($i = 0; $i -lt 30; $i++) {
            [System.Windows.Forms.Application]::DoEvents()
            Start-Sleep -Seconds 1
            if (Test-OllamaApi) { $ready = $true; break }
        }
        if (-not $ready) { Add-Log 'Ollama is installed but its local API did not become ready. You can start Ollama from the Start menu later.'; return }
    }

    $modelList = (& $ollamaExe list 2>&1 | Out-String)
    if ($modelList -notmatch '(?im)^\s*llama3\.2(?::|\s)') {
        $answer = Show-Notice -Message "Ollama is running, but llama3.2 is not listed.`r`n`r`nDownload llama3.2 now? It requires several gigabytes of additional storage and an internet connection." -Title 'Download Llama 3.2?' -Buttons YesNo -Icon Question
        if ($answer -eq [System.Windows.Forms.DialogResult]::Yes) {
            Invoke-External -FilePath $ollamaExe -Arguments @('pull', 'llama3.2') -WorkingDirectory $script:Root -DisplayName 'Download Ollama model llama3.2'
        } else {
            Add-Log 'User skipped llama3.2 download. Ollama-backed prompt assistance will not be available until the model is pulled.'
        }
    } else {
        Add-Log 'Ollama model llama3.2 is already available.'
    }
}

function Install-PipPackages {
    param([string]$PythonExe, [string[]]$Packages, [string]$GroupName)
    if (-not $Packages -or $Packages.Count -eq 0) { return }
    Add-Log "Installing $GroupName Python packages into ai-worker\.venv."
    $pipArguments = @('-m', 'pip', 'install', '--prefer-binary') + $Packages
    Invoke-External -FilePath $PythonExe -Arguments $pipArguments -WorkingDirectory (Join-Path $script:Root 'ai-worker') -DisplayName "Install $GroupName Python dependencies"
}

function Install-AceStepSource {
    param([string]$PythonExe)
    $target = Join-Path $script:Root 'ai-worker\ACE-Step-1.5'
    if ((Test-Path $target) -and -not (Test-Path (Join-Path $target 'pyproject.toml')) -and -not (Test-Path (Join-Path $target 'setup.py'))) {
        throw "The folder '$target' already exists but is not a recognised ACE-Step source checkout. Rename or inspect it manually; the installer will not delete it."
    }
    if (-not (Test-Path (Join-Path $target 'pyproject.toml')) -and -not (Test-Path (Join-Path $target 'setup.py'))) {
        Add-Log 'Fetching the official ACE-Step 1.5 source archive.'
        $zipPath = Join-Path $env:TEMP 'ACE-Step-1.5-main.zip'
        $extractRoot = Join-Path $env:TEMP 'ACE-Step-1.5-extract'
        if (Test-Path $extractRoot) { Remove-Item $extractRoot -Recurse -Force }
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri 'https://github.com/ACE-Step/ACE-Step-1.5/archive/refs/heads/main.zip' -OutFile $zipPath -UseBasicParsing
        Expand-Archive -Path $zipPath -DestinationPath $extractRoot -Force
        $extracted = Join-Path $extractRoot 'ACE-Step-1.5-main'
        if (-not (Test-Path $extracted)) { throw 'The ACE-Step archive did not contain the expected ACE-Step-1.5-main folder.' }
        Move-Item -Path $extracted -Destination $target
        Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
        Remove-Item $extractRoot -Recurse -Force -ErrorAction SilentlyContinue
    } else {
        Add-Log 'ACE-Step source already exists; reusing it.'
    }
    Invoke-External -FilePath $PythonExe -Arguments @('-m', 'pip', 'install', '--no-deps', '-e', $target) -WorkingDirectory (Join-Path $script:Root 'ai-worker') -DisplayName 'Install ACE-Step 1.5 package into venv'
}

function Download-AceWeights {
    param([string]$PythonExe)
    $code = "from pathlib import Path; import sys; root=Path.cwd(); sys.path.insert(0, str(root/'ai-worker'/'ACE-Step-1.5')); from acestep.model_downloader import download_main_model, download_submodel; cp=root/'ai-worker'/'ACE-Step-1.5'/'checkpoints'; download_main_model(cp); download_submodel('acestep-v15-sft', cp)"
    Invoke-External -FilePath $PythonExe -Arguments @('-c', $code) -WorkingDirectory $script:Root -DisplayName 'Download ACE-Step model checkpoints (large download)'
}

function Verify-PythonEnvironment {
    param([string]$PythonExe)
    $coreCode = 'import fastapi,uvicorn,pydantic,dotenv,truststore,numpy,PIL,cv2,scipy,librosa,soundfile,torch; import main; print("CORE_IMPORT_OK; torch=" + torch.__version__ + "; cuda=" + str(torch.cuda.is_available()))'
    Invoke-External -FilePath $PythonExe -Arguments @('-c', $coreCode) -WorkingDirectory (Join-Path $script:Root 'ai-worker') -DisplayName 'Verify AI worker core imports'
    if ($script:FeatureImage) {
        $imageCode = 'import diffusers,transformers,accelerate,huggingface_hub,pillow_heif,skimage,simple_lama_inpainting,realesrgan,basicsr,gfpgan,facexlib; print("IMAGE_IMPORTS_OK")'
        Invoke-External -FilePath $PythonExe -Arguments @('-c', $imageCode) -WorkingDirectory (Join-Path $script:Root 'ai-worker') -DisplayName 'Verify image feature imports'
    }
    if ($script:FeatureVideo) {
        $videoCode = 'import diffusers,transformers,moviepy,imageio,imageio_ffmpeg; print("VIDEO_IMPORTS_OK")'
        Invoke-External -FilePath $PythonExe -Arguments @('-c', $videoCode) -WorkingDirectory (Join-Path $script:Root 'ai-worker') -DisplayName 'Verify video feature imports'
    }
    if ($script:FeatureAudio) {
        $audioCode = 'import TTS,resemblyzer,edge_tts,soxr,numba,vector_quantize_pytorch,modelscope; import acestep; print("AUDIO_IMPORTS_OK")'
        Invoke-External -FilePath $PythonExe -Arguments @('-c', $audioCode) -WorkingDirectory (Join-Path $script:Root 'ai-worker') -DisplayName 'Verify voice and music feature imports'
    }
}

function Run-Installation {
    $script:FeatureImage = $script:ChkImage.Checked
    $script:FeatureVideo = $script:ChkVideo.Checked
    $script:FeatureAudio = $script:ChkAudio.Checked
    $script:OllamaEnabled = $script:ChkOllama.Checked
    $script:DownloadAceWeights = $script:ChkAceWeights.Checked
    $script:InstallTests = $script:ChkTests.Checked
    $script:UseCuda = $script:ChkCuda.Checked

    if (-not ($script:FeatureImage -or $script:FeatureVideo -or $script:FeatureAudio)) {
        $answer = Show-Notice -Message "No optional generative feature group is selected. The installer will still install the application and its minimum AI-worker runtime so the services can start. Feature-specific operations will need their packages added later." -Title 'Install core only?' -Buttons YesNo -Icon Warning
        if ($answer -ne [System.Windows.Forms.DialogResult]::Yes) { return }
    }
    if ($script:DownloadAceWeights -and -not $script:FeatureAudio) {
        Show-Notice -Message 'Select Voice & Audio before selecting ACE-Step model downloads.' -Icon Warning | Out-Null
        return
    }

    if (-not (Test-Path (Join-Path $script:Root 'package.json')) -or -not (Test-Path (Join-Path $script:Root 'ai-worker\main.py')) -or -not (Test-Path (Join-Path $script:Root 'start-dev.ps1'))) {
        throw 'The installer must be placed in the root of the extracted MultiModal-AI-Generative-Studio repository (same folder as package.json and start-dev.ps1).'
    }

    $script:LogPath = Join-Path $script:Root ("installer-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
    $script:LogWriter = [System.IO.StreamWriter]::new($script:LogPath, $true, [System.Text.Encoding]::UTF8)
    $script:LogWriter.AutoFlush = $true
    Add-Log "Installer started. Project root: $script:Root"

    $script:Progress.Style = [System.Windows.Forms.ProgressBarStyle]::Marquee
    $script:Progress.MarqueeAnimationSpeed = 25
    $script:TxtStatus.Text = 'Installing selected components. This can take a while; keep this window open.'
    $script:BtnInstall.Enabled = $false

    try {
        $tools = Ensure-SystemPrerequisites
        $pythonExe = $tools.Python
        $cmdExe = $tools.Cmd
        $aiDir = Join-Path $script:Root 'ai-worker'
        $venvDir = Join-Path $aiDir '.venv'
        $venvPython = Join-Path $venvDir 'Scripts\python.exe'

        if (-not (Test-Path $venvPython)) {
            Invoke-External -FilePath $pythonExe -Arguments @('-m', 'venv', $venvDir) -WorkingDirectory $aiDir -DisplayName 'Create project Python virtual environment'
        } else {
            Add-Log 'Existing ai-worker\.venv detected; reusing it. No existing environment will be deleted.'
        }
        if (-not (Test-Path $venvPython)) { throw 'The Python virtual environment was not created successfully.' }

        Invoke-External -FilePath $venvPython -Arguments @('-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools', 'wheel') -WorkingDirectory $aiDir -DisplayName 'Upgrade pip build tools inside venv'

        if ($script:UseCuda) {
            Add-Log 'Installing the repository-documented PyTorch CUDA 12.4 wheels.'
            Invoke-External -FilePath $venvPython -Arguments @('-m', 'pip', 'install', '--index-url', 'https://download.pytorch.org/whl/cu124', 'torch==2.6.0', 'torchvision==0.21.0', 'torchaudio==2.6.0') -WorkingDirectory $aiDir -DisplayName 'Install PyTorch CUDA 12.4'
        } else {
            Add-Log 'Installing CPU-only PyTorch wheels.'
            Invoke-External -FilePath $venvPython -Arguments @('-m', 'pip', 'install', '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch==2.6.0', 'torchvision==0.21.0', 'torchaudio==2.6.0') -WorkingDirectory $aiDir -DisplayName 'Install CPU-only PyTorch'
        }

        $corePackages = @(
            'fastapi>=0.115.0', 'uvicorn[standard]>=0.32.0', 'pydantic>=2.9.0',
            'python-dotenv>=1.0.0', 'truststore>=0.10.0', 'numpy==1.26.4',
            'pillow>=10.4.0', 'opencv-python>=4.10.0', 'scipy>=1.13.0',
            'librosa>=0.10.2', 'soundfile>=0.12.1'
        )
        Install-PipPackages -PythonExe $venvPython -Packages $corePackages -GroupName 'Core worker'

        $aiCommon = @()
        if ($script:FeatureImage -or $script:FeatureVideo -or $script:FeatureAudio) {
            $aiCommon = @('transformers>=4.46.0', 'accelerate>=1.0.0', 'safetensors>=0.4.5', 'huggingface_hub>=1.0.0', 'einops>=0.8.0')
            Install-PipPackages -PythonExe $venvPython -Packages $aiCommon -GroupName 'Shared AI model runtime'
        }
        if ($script:FeatureImage -or $script:FeatureVideo) {
            Install-PipPackages -PythonExe $venvPython -Packages @('diffusers>=0.43.0') -GroupName 'Diffusers image/video engine'
        }

        if ($script:FeatureImage) {
            $imagePackages = @(
                'pillow-heif>=1.0.0', 'scikit-image>=0.24.0', 'pypdf>=5.0.0',
                'simple-lama-inpainting>=0.1.2', 'realesrgan>=0.3.0',
                'basicsr>=1.4.2', 'gfpgan>=1.3.8', 'facexlib>=0.3.0'
            )
            Install-PipPackages -PythonExe $venvPython -Packages $imagePackages -GroupName 'Photo Studio'
        }
        if ($script:FeatureVideo) {
            $videoPackages = @('moviepy>=2.0.0', 'imageio>=2.36.0', 'imageio-ffmpeg>=0.5.0', 'pypdf>=5.0.0')
            Install-PipPackages -PythonExe $venvPython -Packages $videoPackages -GroupName 'Video Director'
        }
        if ($script:FeatureAudio) {
            $audioPackages = @(
                'coqui-tts>=0.25.0', 'Resemblyzer>=0.1.4', 'edge-tts>=7.0.0',
                'soxr>=0.5.0', 'webrtcvad-wheels>=2.0.14', 'numba>=0.60.0',
                'loguru>=0.7.3', 'vector-quantize-pytorch>=1.27.15',
                'toml>=0.10.2', 'xxhash>=3.5.0', 'modelscope>=1.20.0'
            )
            Install-PipPackages -PythonExe $venvPython -Packages $audioPackages -GroupName 'Voice and Audio Studio'
            Install-AceStepSource -PythonExe $venvPython
            if ($script:DownloadAceWeights) {
                $answer = Show-Notice -Message 'ACE-Step model and SFT checkpoints are a very large download (roughly 14 GB according to the project README). Download them now? Ensure you have enough disk space and a stable internet connection.' -Title 'Download large audio models?' -Buttons YesNo -Icon Warning
                if ($answer -eq [System.Windows.Forms.DialogResult]::Yes) {
                    Download-AceWeights -PythonExe $venvPython
                } else {
                    Add-Log 'User skipped ACE-Step checkpoint download. Music generation may need model files downloaded/configured before the first full run.'
                }
            }
        }
        if ($script:InstallTests) {
            Install-PipPackages -PythonExe $venvPython -Packages @('pytest>=8.3.0', 'httpx>=0.27.0', 'playwright>=1.50.0') -GroupName 'Developer test tools'
            Invoke-External -FilePath $venvPython -Arguments @('-m', 'playwright', 'install', 'chromium') -WorkingDirectory $script:Root -DisplayName 'Install Playwright Chromium browser'
        }

        $envPath = Join-Path $script:Root '.env'
        if (-not (Test-Path $envPath)) {
            Copy-Item (Join-Path $script:Root '.env.example') $envPath
            Add-Log 'Created .env from .env.example; existing .env files are never overwritten.'
        } else {
            Add-Log 'Existing .env found; kept it unchanged.'
        }

        Invoke-External -FilePath $cmdExe -Arguments @('/d', '/c', 'npm run install:all') -WorkingDirectory $script:Root -DisplayName 'Install frontend and server npm dependencies'
        Invoke-External -FilePath $cmdExe -Arguments @('/d', '/c', 'npm run build') -WorkingDirectory $script:Root -DisplayName 'Build Express server and React frontend'
        Verify-PythonEnvironment -PythonExe $venvPython
        try {
            Setup-Ollama
        } catch {
            Add-Log "Ollama setup could not finish: $($_.Exception.Message)"
            Show-Notice -Message "The application dependencies were installed, but Ollama setup did not finish:`r`n$($_.Exception.Message)`r`n`r`nYou can install Ollama later from https://ollama.com/download/windows." -Title 'Ollama setup warning' -Icon Warning | Out-Null
        }

        $manifest = [ordered]@{
            installedAt = (Get-Date).ToString('o')
            python = '3.11'
            pythonEnvironment = 'ai-worker/.venv'
            torchMode = $(if ($script:UseCuda) { 'CUDA 12.4' } else { 'CPU' })
            photoStudio = $script:FeatureImage
            videoDirector = $script:FeatureVideo
            voiceAndAudio = $script:FeatureAudio
            aceStepCheckpointsRequested = $script:DownloadAceWeights
            ollamaSetupRequested = $script:OllamaEnabled
            testTools = $script:InstallTests
        }
        $manifest | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $script:Root '.nays-install.json') -Encoding UTF8
        Add-Log 'Installation and verification steps completed successfully.'
        Add-Log "Log saved to: $script:LogPath"
        $script:TxtStatus.Text = 'Installation completed. Review the log and use RUN-STUDIO.bat to start the app.'
        $script:Progress.Style = [System.Windows.Forms.ProgressBarStyle]::Blocks
        $script:Progress.Value = 100
        Show-Notice -Message "Installation completed and basic worker imports plus the frontend/server build passed.`r`n`r`nLog: $script:LogPath`r`n`r`nUse RUN-STUDIO.bat to start the project." -Title 'Installation completed' -Icon Information | Out-Null
    } catch {
        Add-Log "INSTALLATION FAILED: $($_.Exception.Message)"
        $script:TxtStatus.Text = 'Installation stopped. See the log for the exact failing command.'
        $script:Progress.Style = [System.Windows.Forms.ProgressBarStyle]::Blocks
        Show-Notice -Message "Installation did not complete.`r`n`r`n$($_.Exception.Message)`r`n`r`nThe existing project files and virtual environment were not deleted. See the installer log for details." -Title 'Installation failed' -Icon Error | Out-Null
    } finally {
        $script:BtnInstall.Enabled = $true
        if ($script:LogWriter) { $script:LogWriter.Flush(); $script:LogWriter.Dispose(); $script:LogWriter = $null }
    }
}

# Validate the repository before showing the wizard.
if (-not (Test-Path (Join-Path $script:Root 'package.json')) -or -not (Test-Path (Join-Path $script:Root 'ai-worker\main.py'))) {
    [System.Windows.Forms.MessageBox]::Show("Place Install-NaysImaginations.ps1 and INSTALL.bat in the root of the extracted repository (the same folder as package.json).`r`n`r`nCurrent folder: $script:Root", 'Wrong folder', 'OK', 'Error') | Out-Null
    exit 1
}

$form = New-Object System.Windows.Forms.Form
$script:Form = $form
$form.Text = "Nay's Imaginations - Beginner Installer"
$form.StartPosition = 'CenterScreen'
$form.Size = New-Object System.Drawing.Size(860, 760)
$form.MinimumSize = New-Object System.Drawing.Size(860, 760)
$form.MaximizeBox = $false
$form.BackColor = [System.Drawing.Color]::FromArgb(20, 16, 31)
$form.ForeColor = [System.Drawing.Color]::White
$form.Font = New-Object System.Drawing.Font('Segoe UI', 9)

$header = New-Object System.Windows.Forms.Label
$header.Text = "NAY'S IMAGINATIONS`r`nFirst-time setup wizard"
$header.Font = New-Object System.Drawing.Font('Segoe UI', 20, [System.Drawing.FontStyle]::Bold)
$header.ForeColor = [System.Drawing.Color]::FromArgb(196, 164, 255)
$header.Location = New-Object System.Drawing.Point(24, 18)
$header.Size = New-Object System.Drawing.Size(790, 62)
$form.Controls.Add($header)

$intro = New-Object System.Windows.Forms.Label
$intro.Text = 'Choose which AI feature libraries to install. Core runtime packages are always installed so the worker can start. Large model weights are downloaded separately, usually on first use.'
$intro.Location = New-Object System.Drawing.Point(27, 88)
$intro.Size = New-Object System.Drawing.Size(790, 42)
$intro.ForeColor = [System.Drawing.Color]::FromArgb(220, 216, 232)
$form.Controls.Add($intro)

$featureGroup = New-Object System.Windows.Forms.GroupBox
$featureGroup.Text = 'Optional AI feature packages'
$featureGroup.Location = New-Object System.Drawing.Point(25, 138)
$featureGroup.Size = New-Object System.Drawing.Size(395, 212)
$featureGroup.ForeColor = [System.Drawing.Color]::FromArgb(221, 205, 255)
$form.Controls.Add($featureGroup)

$script:ChkImage = New-Object System.Windows.Forms.CheckBox
$script:ChkImage.Text = 'Photo Studio - inpainting, LaMa, upscaling, face tools'
$script:ChkImage.Checked = $true
$script:ChkImage.Location = New-Object System.Drawing.Point(16, 30)
$script:ChkImage.Size = New-Object System.Drawing.Size(365, 28)
$featureGroup.Controls.Add($script:ChkImage)

$script:ChkVideo = New-Object System.Windows.Forms.CheckBox
$script:ChkVideo.Text = 'Video Director - AnimateDiff and video assembly'
$script:ChkVideo.Checked = $false
$script:ChkVideo.Location = New-Object System.Drawing.Point(16, 68)
$script:ChkVideo.Size = New-Object System.Drawing.Size(365, 28)
$featureGroup.Controls.Add($script:ChkVideo)

$script:ChkAudio = New-Object System.Windows.Forms.CheckBox
$script:ChkAudio.Text = 'Voice & Audio - XTTS, TTS, MusicGen and ACE-Step'
$script:ChkAudio.Checked = $false
$script:ChkAudio.Location = New-Object System.Drawing.Point(16, 106)
$script:ChkAudio.Size = New-Object System.Drawing.Size(365, 28)
$featureGroup.Controls.Add($script:ChkAudio)

$script:ChkAceWeights = New-Object System.Windows.Forms.CheckBox
$script:ChkAceWeights.Text = 'Also download full ACE-Step music model weights (~14 GB)'
$script:ChkAceWeights.Checked = $false
$script:ChkAceWeights.Location = New-Object System.Drawing.Point(34, 145)
$script:ChkAceWeights.Size = New-Object System.Drawing.Size(345, 40)
$script:ChkAceWeights.ForeColor = [System.Drawing.Color]::FromArgb(255, 211, 143)
$featureGroup.Controls.Add($script:ChkAceWeights)

$systemGroup = New-Object System.Windows.Forms.GroupBox
$systemGroup.Text = 'Runtime and optional tools'
$systemGroup.Location = New-Object System.Drawing.Point(435, 138)
$systemGroup.Size = New-Object System.Drawing.Size(380, 212)
$systemGroup.ForeColor = [System.Drawing.Color]::FromArgb(221, 205, 255)
$form.Controls.Add($systemGroup)

$script:ChkOllama = New-Object System.Windows.Forms.CheckBox
$script:ChkOllama.Text = 'Set up Ollama and ask before installing if missing'
$script:ChkOllama.Checked = $true
$script:ChkOllama.Location = New-Object System.Drawing.Point(16, 30)
$script:ChkOllama.Size = New-Object System.Drawing.Size(350, 36)
$systemGroup.Controls.Add($script:ChkOllama)

$script:ChkCuda = New-Object System.Windows.Forms.CheckBox
$script:ChkCuda.Text = 'Use NVIDIA CUDA 12.4 PyTorch (uncheck for CPU-only)'
$script:ChkCuda.Checked = $false
$script:ChkCuda.Location = New-Object System.Drawing.Point(16, 76)
$script:ChkCuda.Size = New-Object System.Drawing.Size(350, 38)
$systemGroup.Controls.Add($script:ChkCuda)

$script:ChkTests = New-Object System.Windows.Forms.CheckBox
$script:ChkTests.Text = 'Install developer test tools (pytest + Playwright browser)'
$script:ChkTests.Checked = $false
$script:ChkTests.Location = New-Object System.Drawing.Point(16, 124)
$script:ChkTests.Size = New-Object System.Drawing.Size(350, 42)
$systemGroup.Controls.Add($script:ChkTests)

$gpuInfo = New-Object System.Windows.Forms.Label
$gpuInfo.Text = 'GPU check: detecting NVIDIA GPU...'
$gpuInfo.Location = New-Object System.Drawing.Point(27, 362)
$gpuInfo.Size = New-Object System.Drawing.Size(790, 25)
$gpuInfo.ForeColor = [System.Drawing.Color]::FromArgb(177, 218, 206)
$form.Controls.Add($gpuInfo)
try {
    $nvidia = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue
    if ($nvidia) {
        $gpuOutput = (& $nvidia.Source --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($LASTEXITCODE -eq 0 -and $gpuOutput) {
            $gpuInfo.Text = "NVIDIA GPU detected: $gpuOutput. CUDA 12.4 is available as an install choice; make sure your driver is up to date."
            $script:ChkCuda.Checked = $true
        } else { $gpuInfo.Text = 'No working NVIDIA CUDA device detected. CPU-only PyTorch is selected.' }
    } else { $gpuInfo.Text = 'No NVIDIA driver tool detected. CPU-only PyTorch is selected; NVIDIA CUDA can be selected manually if appropriate.' }
} catch { $gpuInfo.Text = 'GPU detection was inconclusive. CPU-only PyTorch is selected by default.' }
$form.Controls.Add($gpuInfo)

$warning = New-Object System.Windows.Forms.Label
$warning.Text = 'Important: the original app still displays all studio tabs. Unselected feature libraries are not installed, so those AI actions may need their feature pack added later by re-running this wizard. Ollama is installed separately as a Windows application; it cannot live inside Python venv.'
$warning.Location = New-Object System.Drawing.Point(27, 392)
$warning.Size = New-Object System.Drawing.Size(790, 44)
$warning.ForeColor = [System.Drawing.Color]::FromArgb(255, 211, 143)
$form.Controls.Add($warning)

$script:TxtLog = New-Object System.Windows.Forms.TextBox
$script:TxtLog.Multiline = $true
$script:TxtLog.ReadOnly = $true
$script:TxtLog.ScrollBars = 'Vertical'
$script:TxtLog.BackColor = [System.Drawing.Color]::FromArgb(10, 8, 16)
$script:TxtLog.ForeColor = [System.Drawing.Color]::FromArgb(215, 226, 220)
$script:TxtLog.Font = New-Object System.Drawing.Font('Consolas', 8)
$script:TxtLog.Location = New-Object System.Drawing.Point(27, 445)
$script:TxtLog.Size = New-Object System.Drawing.Size(790, 185)
$form.Controls.Add($script:TxtLog)

$script:Progress = New-Object System.Windows.Forms.ProgressBar
$script:Progress.Location = New-Object System.Drawing.Point(27, 640)
$script:Progress.Size = New-Object System.Drawing.Size(790, 16)
$script:Progress.Style = [System.Windows.Forms.ProgressBarStyle]::Blocks
$form.Controls.Add($script:Progress)

$script:TxtStatus = New-Object System.Windows.Forms.Label
$script:TxtStatus.Text = 'Ready. Select your feature packs, then click Install Selected.'
$script:TxtStatus.Location = New-Object System.Drawing.Point(27, 663)
$script:TxtStatus.Size = New-Object System.Drawing.Size(520, 28)
$script:TxtStatus.ForeColor = [System.Drawing.Color]::FromArgb(220, 216, 232)
$form.Controls.Add($script:TxtStatus)

$script:BtnInstall = New-Object System.Windows.Forms.Button
$script:BtnInstall.Text = 'Install Selected'
$script:BtnInstall.Location = New-Object System.Drawing.Point(625, 660)
$script:BtnInstall.Size = New-Object System.Drawing.Size(122, 34)
$script:BtnInstall.BackColor = [System.Drawing.Color]::FromArgb(117, 79, 180)
$script:BtnInstall.ForeColor = [System.Drawing.Color]::White
$script:BtnInstall.FlatStyle = 'Flat'
$form.Controls.Add($script:BtnInstall)

$btnClose = New-Object System.Windows.Forms.Button
$btnClose.Text = 'Close'
$btnClose.Location = New-Object System.Drawing.Point(753, 660)
$btnClose.Size = New-Object System.Drawing.Size(64, 34)
$btnClose.BackColor = [System.Drawing.Color]::FromArgb(55, 48, 68)
$btnClose.ForeColor = [System.Drawing.Color]::White
$btnClose.FlatStyle = 'Flat'
$btnClose.Add_Click({ $form.Close() })
$form.Controls.Add($btnClose)

$script:BtnInstall.Add_Click({ Run-Installation })
$form.Add_Shown({ Add-Log "Wizard ready. Repository root: $script:Root" })
[void]$form.ShowDialog()
