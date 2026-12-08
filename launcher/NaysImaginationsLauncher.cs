using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Net.Sockets;
using System.Reflection;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace NaysImaginationsLauncher
{
    public class LauncherForm : Form
    {
        private const string FallbackProjectRoot = @"E:\Software_Coding\AI Generated Projects\ANTIGRAVITY\generative-studio";
        private const string FallbackNodeExe = @"C:\Program Files\nodejs\node.exe";

        private readonly string _rootDir;
        private Process _aiProc;
        private Process _serverProc;
        private bool _ownsAiProc;
        private bool _ownsServerProc;
        private string _aiError;
        private string _serverError;

        private Label _statusAi;
        private Label _statusServer;
        private Label _statusOllama;
        private Label _hintLabel;
        private Button _btnAppMode;
        private Button _btnBrowserMode;
        private System.Windows.Forms.Timer _pollTimer;

        public LauncherForm()
        {
            _rootDir = ResolveProjectRoot();
            InitializeUi();
            Shown += async (s, e) => await StartBackendServicesAsync();
            FormClosing += (s, e) => StopOwnedProcesses();
        }

        public static string ResolveProjectRoot()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string[] candidates = new[]
            {
                baseDir,
                Path.GetFullPath(Path.Combine(baseDir, "..")),
                FallbackProjectRoot
            };

            foreach (string dir in candidates)
            {
                if (File.Exists(Path.Combine(dir, "server", "dist", "index.js")))
                {
                    return dir;
                }
            }
            return FallbackProjectRoot;
        }

        public static string ResolveNodeExecutable()
        {
            if (File.Exists(FallbackNodeExe))
            {
                return FallbackNodeExe;
            }
            return "node";
        }

        private static Stream OpenEmbeddedOrFile(string resourceName, string fallbackFilePath)
        {
            var asm = Assembly.GetExecutingAssembly();
            Stream res = asm.GetManifestResourceStream(resourceName);
            if (res != null) return res;
            if (File.Exists(fallbackFilePath))
            {
                return File.OpenRead(fallbackFilePath);
            }
            return null;
        }

        private void InitializeUi()
        {
            Text = "Nay's Imaginations";
            ClientSize = new Size(490, 525);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(9, 7, 15);
            ForeColor = Color.FromArgb(245, 240, 255);

            using (Stream icoStream = OpenEmbeddedOrFile("nays-logo.ico", Path.Combine(_rootDir, "launcher", "nays-logo.ico")))
            {
                if (icoStream != null)
                {
                    Icon = new Icon(icoStream);
                }
            }

            // Dark matte violet logo showcase card with ambient purple halo
            Panel logoCard = new Panel
            {
                Size = new Size(360, 196),
                Location = new Point(65, 22),
                BackColor = Color.FromArgb(16, 12, 28)
            };
            logoCard.Paint += (s, e) =>
            {
                Graphics g = e.Graphics;
                g.SmoothingMode = SmoothingMode.AntiAlias;
                using (var path = new GraphicsPath())
                {
                    path.AddEllipse(-30, -20, logoCard.Width + 60, logoCard.Height + 40);
                    using (var pgb = new PathGradientBrush(path))
                    {
                        pgb.CenterColor = Color.FromArgb(72, 139, 92, 246);
                        pgb.SurroundColors = new[] { Color.FromArgb(0, 16, 12, 28) };
                        g.FillEllipse(pgb, -30, -20, logoCard.Width + 60, logoCard.Height + 40);
                    }
                }
                using (var pen = new Pen(Color.FromArgb(150, 139, 92, 246), 2))
                {
                    g.DrawRectangle(pen, 1, 1, logoCard.Width - 3, logoCard.Height - 3);
                }
            };

            PictureBox logoBox = new PictureBox
            {
                Size = new Size(280, 160),
                Location = new Point(40, 18),
                SizeMode = PictureBoxSizeMode.Zoom,
                BackColor = Color.Transparent
            };
            using (Stream pngStream = OpenEmbeddedOrFile("nays-logo.png", Path.Combine(_rootDir, "frontend", "public", "nays-logo.png")))
            {
                if (pngStream != null)
                {
                    logoBox.Image = Image.FromStream(pngStream);
                }
            }
            logoCard.Controls.Add(logoBox);
            Controls.Add(logoCard);

            Label titleLabel = new Label
            {
                Text = "NAY'S IMAGINATIONS",
                UseMnemonic = false,
                Font = new Font("Segoe UI", 15, FontStyle.Bold),
                ForeColor = Color.FromArgb(245, 238, 255),
                TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(450, 32),
                Location = new Point(20, 228)
            };
            Controls.Add(titleLabel);

            Label subLabel = new Label
            {
                Text = "Regional AI Synthesis & Precision Photo Studio",
                UseMnemonic = false,
                Font = new Font("Segoe UI", 9, FontStyle.Regular),
                ForeColor = Color.FromArgb(196, 181, 253),
                TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(450, 20),
                Location = new Point(20, 260)
            };
            Controls.Add(subLabel);

            Panel statusPanel = new Panel
            {
                Size = new Size(410, 96),
                Location = new Point(40, 290),
                BackColor = Color.FromArgb(17, 12, 29)
            };
            statusPanel.Paint += (s, e) =>
            {
                using (var pen = new Pen(Color.FromArgb(65, 139, 92, 246), 1))
                {
                    e.Graphics.DrawRectangle(pen, 0, 0, statusPanel.Width - 1, statusPanel.Height - 1);
                }
            };

            _statusAi = new Label
            {
                Text = "● GPU AI Worker (:8000): Checking...",
                UseMnemonic = false,
                Font = new Font("Segoe UI", 9),
                ForeColor = Color.FromArgb(216, 180, 254),
                Location = new Point(14, 12),
                Size = new Size(382, 22)
            };
            _statusServer = new Label
            {
                Text = "● App Server (:3001): Checking...",
                UseMnemonic = false,
                Font = new Font("Segoe UI", 9),
                ForeColor = Color.FromArgb(216, 180, 254),
                Location = new Point(14, 38),
                Size = new Size(382, 22)
            };
            _statusOllama = new Label
            {
                Text = "● Ollama 3.2 (:11434): Checking...",
                UseMnemonic = false,
                Font = new Font("Segoe UI", 9),
                ForeColor = Color.FromArgb(216, 180, 254),
                Location = new Point(14, 64),
                Size = new Size(382, 22)
            };
            statusPanel.Controls.Add(_statusAi);
            statusPanel.Controls.Add(_statusServer);
            statusPanel.Controls.Add(_statusOllama);
            Controls.Add(statusPanel);

            _btnAppMode = new Button
            {
                Text = "Open in Desktop App",
                UseMnemonic = false,
                Font = new Font("Segoe UI", 10, FontStyle.Bold),
                Size = new Size(198, 42),
                Location = new Point(40, 400),
                BackColor = Color.FromArgb(46, 33, 74),
                ForeColor = Color.FromArgb(180, 165, 210),
                FlatStyle = FlatStyle.Flat,
                Enabled = false,
                Cursor = Cursors.Hand
            };
            _btnAppMode.FlatAppearance.BorderColor = Color.FromArgb(167, 139, 250);
            _btnAppMode.Click += (s, e) => LaunchAppWindow();
            Controls.Add(_btnAppMode);

            _btnBrowserMode = new Button
            {
                Text = "Open in Browser",
                UseMnemonic = false,
                Font = new Font("Segoe UI", 10, FontStyle.Bold),
                Size = new Size(198, 42),
                Location = new Point(252, 400),
                BackColor = Color.FromArgb(30, 22, 50),
                ForeColor = Color.FromArgb(180, 165, 210),
                FlatStyle = FlatStyle.Flat,
                Enabled = false,
                Cursor = Cursors.Hand
            };
            _btnBrowserMode.FlatAppearance.BorderColor = Color.FromArgb(109, 40, 217);
            _btnBrowserMode.Click += (s, e) => LaunchBrowser();
            Controls.Add(_btnBrowserMode);

            Button btnExit = new Button
            {
                Text = "Stop Services & Exit",
                UseMnemonic = false,
                Font = new Font("Segoe UI", 8.5f),
                Size = new Size(410, 30),
                Location = new Point(40, 454),
                BackColor = Color.FromArgb(20, 15, 32),
                ForeColor = Color.FromArgb(196, 181, 253),
                FlatStyle = FlatStyle.Flat,
                Cursor = Cursors.Hand
            };
            btnExit.FlatAppearance.BorderColor = Color.FromArgb(55, 43, 86);
            btnExit.Click += (s, e) => Close();
            Controls.Add(btnExit);

            _hintLabel = new Label
            {
                Text = "Workspace: " + _rootDir,
                UseMnemonic = false,
                Font = new Font("Segoe UI", 7.5f),
                ForeColor = Color.FromArgb(140, 122, 178),
                TextAlign = ContentAlignment.MiddleCenter,
                Location = new Point(20, 492),
                Size = new Size(450, 20)
            };
            Controls.Add(_hintLabel);

            _pollTimer = new System.Windows.Forms.Timer { Interval = 1000 };
            _pollTimer.Tick += (s, e) => RefreshStatus();
            _pollTimer.Start();
            RefreshStatus();
        }

        private async Task StartBackendServicesAsync()
        {
            await Task.Run(() =>
            {
                if (!IsPortOpen("127.0.0.1", 8000))
                {
                    string py = Path.Combine(_rootDir, "ai-worker", ".venv", "Scripts", "python.exe");
                    if (!File.Exists(py))
                    {
                        _aiError = "Missing python venv at " + py;
                    }
                    else
                    {
                        _aiProc = StartHiddenProcess(
                            py,
                            "-m uvicorn main:app --host 127.0.0.1 --port 8000",
                            Path.Combine(_rootDir, "ai-worker"),
                            out _aiError
                        );
                        _ownsAiProc = _aiProc != null;
                    }
                }

                if (!IsPortOpen("127.0.0.1", 3001))
                {
                    string serverEntry = Path.Combine(_rootDir, "server", "dist", "index.js");
                    if (!File.Exists(serverEntry))
                    {
                        _serverError = "Missing server build at " + serverEntry;
                    }
                    else
                    {
                        string nodeExe = ResolveNodeExecutable();
                        _serverProc = StartHiddenProcess(
                            nodeExe,
                            "\"" + serverEntry + "\"",
                            Path.Combine(_rootDir, "server"),
                            out _serverError
                        );
                        _ownsServerProc = _serverProc != null;
                    }
                }
            });

            RefreshStatus();
        }

        private Process StartHiddenProcess(string fileName, string args, string workDir, out string errMsg)
        {
            errMsg = null;
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = fileName,
                    Arguments = args,
                    WorkingDirectory = workDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WindowStyle = ProcessWindowStyle.Hidden
                };
                return Process.Start(psi);
            }
            catch (Exception ex)
            {
                errMsg = ex.Message;
                return null;
            }
        }

        private void RefreshStatus()
        {
            bool aiUp = IsPortOpen("127.0.0.1", 8000);
            bool srvUp = IsPortOpen("127.0.0.1", 3001);
            bool ollamaUp = IsPortOpen("127.0.0.1", 11434);

            if (aiUp)
            {
                _statusAi.Text = "● GPU AI Worker (:8000): Online & Ready";
                _statusAi.ForeColor = Color.FromArgb(110, 231, 183);
            }
            else if (!string.IsNullOrEmpty(_aiError))
            {
                _statusAi.Text = "● GPU AI Worker (:8000): " + _aiError;
                _statusAi.ForeColor = Color.FromArgb(252, 165, 165);
            }
            else if (_ownsAiProc && _aiProc != null && _aiProc.HasExited)
            {
                _statusAi.Text = "● GPU AI Worker (:8000): Exited (code " + _aiProc.ExitCode + ")";
                _statusAi.ForeColor = Color.FromArgb(252, 165, 165);
            }
            else
            {
                _statusAi.Text = "● GPU AI Worker (:8000): Starting...";
                _statusAi.ForeColor = Color.FromArgb(216, 180, 254);
            }

            if (srvUp)
            {
                _statusServer.Text = "● App Server (:3001): Online & Ready";
                _statusServer.ForeColor = Color.FromArgb(110, 231, 183);
            }
            else if (!string.IsNullOrEmpty(_serverError))
            {
                _statusServer.Text = "● App Server (:3001): " + _serverError;
                _statusServer.ForeColor = Color.FromArgb(252, 165, 165);
            }
            else if (_ownsServerProc && _serverProc != null && _serverProc.HasExited)
            {
                _statusServer.Text = "● App Server (:3001): Exited (code " + _serverProc.ExitCode + ")";
                _statusServer.ForeColor = Color.FromArgb(252, 165, 165);
            }
            else
            {
                _statusServer.Text = "● App Server (:3001): Starting...";
                _statusServer.ForeColor = Color.FromArgb(216, 180, 254);
            }

            _statusOllama.Text = ollamaUp
                ? "● Ollama 3.2 (:11434): Online"
                : "● Ollama 3.2 (:11434): Offline (optional)";
            _statusOllama.ForeColor = ollamaUp
                ? Color.FromArgb(110, 231, 183)
                : Color.FromArgb(252, 211, 77);

            _btnAppMode.Enabled = srvUp;
            _btnBrowserMode.Enabled = srvUp;
            _btnAppMode.BackColor = srvUp ? Color.FromArgb(124, 58, 237) : Color.FromArgb(35, 25, 58);
            _btnAppMode.ForeColor = srvUp ? Color.White : Color.FromArgb(150, 136, 184);
            _btnBrowserMode.BackColor = srvUp ? Color.FromArgb(46, 30, 82) : Color.FromArgb(26, 19, 44);
            _btnBrowserMode.ForeColor = srvUp ? Color.FromArgb(243, 232, 255) : Color.FromArgb(150, 136, 184);
        }

        private void LaunchAppWindow()
        {
            string url = "http://127.0.0.1:3001/";
            string[] candidates = new[]
            {
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86), "Microsoft", "Edge", "Application", "msedge.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Microsoft", "Edge", "Application", "msedge.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Google", "Chrome", "Application", "chrome.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86), "Google", "Chrome", "Application", "chrome.exe")
            };

            foreach (string browserExe in candidates)
            {
                if (File.Exists(browserExe))
                {
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = browserExe,
                        Arguments = "--app=" + url + " --start-fullscreen",
                        UseShellExecute = true
                    });
                    return;
                }
            }
            LaunchBrowser();
        }

        private void LaunchBrowser()
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = "http://127.0.0.1:3001/",
                UseShellExecute = true
            });
        }

        public static bool IsPortOpen(string host, int port)
        {
            try
            {
                using (var client = new TcpClient())
                {
                    var res = client.BeginConnect(host, port, null, null);
                    bool ok = res.AsyncWaitHandle.WaitOne(TimeSpan.FromMilliseconds(350));
                    if (!ok) return false;
                    client.EndConnect(res);
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }

        private void StopOwnedProcesses()
        {
            try { if (_pollTimer != null) _pollTimer.Stop(); } catch { }
            if (_ownsServerProc && _serverProc != null && !_serverProc.HasExited)
            {
                try { _serverProc.Kill(); } catch { }
            }
            if (_ownsAiProc && _aiProc != null && !_aiProc.HasExited)
            {
                try { _aiProc.Kill(); } catch { }
            }
        }

        [STAThread]
        public static int Main(string[] args)
        {
            if (args != null && args.Length > 0 && args[0] == "--self-test")
            {
                string root = ResolveProjectRoot();
                string node = ResolveNodeExecutable();
                bool hasLogo = Assembly.GetExecutingAssembly().GetManifestResourceStream("nays-logo.png") != null;
                bool aiUp = IsPortOpen("127.0.0.1", 8000);
                bool srvUp = IsPortOpen("127.0.0.1", 3001);
                bool ollUp = IsPortOpen("127.0.0.1", 11434);
                Console.WriteLine("Root=" + root);
                Console.WriteLine("Node=" + node);
                Console.WriteLine("EmbeddedLogo=" + hasLogo);
                Console.WriteLine("Ports: ai=" + aiUp + " server=" + srvUp + " ollama=" + ollUp);
                return (hasLogo && File.Exists(Path.Combine(root, "server", "dist", "index.js"))) ? 0 : 1;
            }

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new LauncherForm());
            return 0;
        }
    }
}
