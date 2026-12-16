using System.Diagnostics;
using Mnemonic.App.Core;

namespace Mnemonic.App.Tray;

public sealed class TrayHost : ApplicationContext
{
    private readonly AppSettings _settings;
    private readonly EngineManager _engine;
    private readonly ChatSessionService _chat;
    private readonly OverlayWindow _overlay;
    private readonly BridgeController _bridge;
    private readonly NotifyIcon _notifyIcon;
    private readonly Icon _arcIcon;
    private readonly ToolStripMenuItem _startStopItem;
    private bool _trayHintShown;

    public TrayHost(
        AppSettings settings,
        string settingsPath,
        string engineDir,
        string wwwrootDir,
        IReadOnlyList<string> extraModelRoots,
        uint wakeMessageId,
        bool showOnStart)
    {
        _settings = settings;
        _engine = new EngineManager();
        _chat = new ChatSessionService();
        var downloader = new ModelDownloader();

        _overlay = new OverlayWindow(wwwrootDir, wakeMessageId);
        // Create native HWND immediately so single-instance wake messages reach OverlayWindow even while hidden!
        _ = _overlay.Handle;
        if (_settings.OverloadMode) _overlay.SetOverloadIcon(true);

        _bridge = new BridgeController(
            settings: _settings,
            settingsPath: settingsPath,
            engineDir: engineDir,
            extraModelRoots: extraModelRoots,
            engine: _engine,
            chat: _chat,
            downloader: downloader,
            postToUi: json => _overlay.PostJson(json),
            requestWindowAction: HandleWindowAction,
            pickFolderDialog: PickFolderOnUiThread,
            pickGgufDialog: PickGgufOnUiThread,
            saveJsonDialog: SaveJsonOnUiThread,
            copyClipboard: CopyTextOnUiThread,
            requestAppExit: ExitAppOnUiThread);

        _overlay.AttachBridge(raw => _bridge.HandleMessageAsync(raw));

        _arcIcon = TrayIconFactory.CreateArcIcon();
        _startStopItem = new ToolStripMenuItem("Start Engine", null, async (_, _) => await ToggleEngineAsync());

        var menu = new ContextMenuStrip();
        menu.Items.Add("Open Control Panel", null, (_, _) => ShowTab("ctrl"));
        menu.Items.Add("Open Chat", null, (_, _) => ShowTab("chat"));
        menu.Items.Add("Settings & Updates", null, (_, _) => ShowTab("cfg"));
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add(_startStopItem);
        menu.Items.Add("Run Quick Benchmark", null, (_, _) => _ = _bridge.RunQuickBenchmarkFromTrayAsync());
        menu.Items.Add("Open Models Folder", null, (_, _) =>
        {
            string dir = string.IsNullOrWhiteSpace(_settings.ModelsDir)
                ? AppSettings.SuggestedDefaultModelsDir()
                : _settings.ModelsDir;
            Directory.CreateDirectory(dir);
            var psi = new ProcessStartInfo("explorer.exe") { UseShellExecute = false };
            psi.ArgumentList.Add(dir);
            Process.Start(psi);
        });
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("Exit mnemonic", null, (_, _) => ExitApp());

        _notifyIcon = new NotifyIcon
        {
            Icon = _arcIcon,
            Text = $"mnemonic {AppSettings.AppVersion} — Idle (click to open)",
            ContextMenuStrip = menu,
            Visible = true,
        };
        _notifyIcon.MouseClick += (_, e) =>
        {
            if (e.Button != MouseButtons.Left) return;
            if (_overlay.Visible && _overlay.WindowState != FormWindowState.Minimized)
            {
                _overlay.BringToFront();
                _overlay.Activate();
            }
            else
            {
                ShowTab("ctrl");
            }
        };
        _notifyIcon.DoubleClick += (_, _) =>
        {
            if (_overlay.Visible && _overlay.WindowState != FormWindowState.Minimized) _overlay.HideToTray();
            else ShowTab("ctrl");
        };

        _engine.TelemetryChanged += OnTelemetryChanged;
        UpdateTrayMenuState(_engine.Current);

        if (showOnStart || !_settings.SetupCompleted)
        {
            ShowTab("ctrl");
        }
        else
        {
            _notifyIcon.ShowBalloonTip(
                2500,
                $"mnemonic {AppSettings.AppVersion}",
                "Ready in system tray — double-click icon to open control panel.",
                ToolTipIcon.None);
        }
    }

    private void ShowTab(string tab)
    {
        if (_overlay.InvokeRequired)
        {
            _overlay.BeginInvoke(() => ShowTab(tab));
            return;
        }
        _bridge.SetPendingTab(tab);
        _overlay.ShowPanel(tab);
    }

    private void HandleWindowAction(string action, string? payload)
    {
        if (_overlay.InvokeRequired)
        {
            _overlay.BeginInvoke(() => HandleWindowAction(action, payload));
            return;
        }
        switch (action)
        {
            case "minimize":
                _overlay.MinimizeToTaskbar();
                break;
            case "hide":
                _overlay.HideToTray();
                if (!_trayHintShown)
                {
                    _trayHintShown = true;
                    _notifyIcon.ShowBalloonTip(
                        2500,
                        $"mnemonic {AppSettings.AppVersion}",
                        "Minimized to system tray — click the mnemonic tray icon anytime to reopen.",
                        ToolTipIcon.None);
                }
                break;
            case "ensure_fit":
                if (!string.IsNullOrWhiteSpace(payload))
                {
                    var parts = payload.Split(',');
                    if (parts.Length == 2 && int.TryParse(parts[0], out int fitW) && int.TryParse(parts[1], out int fitH))
                    {
                        _overlay.EnsureMinimumCssSize(fitW, fitH);
                    }
                }
                break;
            case "set_icon_overload":
                {
                    bool ovIcon = payload == "1";
                    _overlay.SetOverloadIcon(ovIcon);
                }
                break;
            case "resize_chat":
                _overlay.ApplySizeMode(compact: false);
                break;
            case "resize_compact":
                _overlay.ApplySizeMode(compact: true);
                break;
            case "drag":
                _overlay.BeginWindowDrag();
                break;
            case "resize":
                _overlay.BeginWindowResize(payload ?? "");
                break;
            case "toggle_max":
                _overlay.ToggleMaximize();
                break;
            case "toggle_fullscreen":
                _overlay.ToggleFullScreen();
                break;
            case "show_tab":
                ShowTab(string.IsNullOrWhiteSpace(payload) ? "ctrl" : payload);
                break;
            case "quit":
                ExitAppOnUiThread();
                break;
        }
    }

    private async Task ToggleEngineAsync()
    {
        if (_engine.Current.State is "ready" or "loading")
        {
            _chat.Stop();
            await _engine.StopServerAsync().ConfigureAwait(false);
        }
        else
        {
            await _bridge.StartQuickFromTrayAsync().ConfigureAwait(false);
        }
    }

    private void OnTelemetryChanged(EngineTelemetry t)
    {
        if (_overlay.IsDisposed) return;
        if (_overlay.InvokeRequired)
        {
            try { _overlay.BeginInvoke(() => UpdateTrayMenuState(t)); } catch { }
            return;
        }
        UpdateTrayMenuState(t);
    }

    private void UpdateTrayMenuState(EngineTelemetry t)
    {
        string tip;
        if (t.State == "ready")
        {
            _startStopItem.Text = $"Stop {t.ModelName} (WS {t.PeakWsGib:F1} GiB)";
            tip = $"mnemonic — {t.ModelName} :{t.Port} ({t.PeakWsGib:F1}G)";
        }
        else if (t.State == "loading")
        {
            _startStopItem.Text = "Stop Loading Engine";
            tip = $"mnemonic — Loading {t.ModelName}...";
        }
        else
        {
            _startStopItem.Text = $"Start {_bridge.SelectedModelDisplayName}";
            tip = $"mnemonic {AppSettings.AppVersion} — Idle (double-click to open)";
        }
        // NotifyIcon.Text hard limit is 63 chars on Windows
        _notifyIcon.Text = tip.Length > 63 ? tip[..63] : tip;
    }

    private string? PickFolderOnUiThread()
    {
        string? res = null;
        void Run()
        {
            using var dlg = new FolderBrowserDialog
            {
                Description = "Select folder for mnemonic MoE models (prefer NVMe D: / non-C: drive)",
                SelectedPath = Directory.Exists(_settings.ModelsDir)
                    ? _settings.ModelsDir
                    : (Directory.Exists(Path.GetPathRoot(_settings.ModelsDir) ?? "")
                        ? Path.GetPathRoot(_settings.ModelsDir)!
                        : AppContext.BaseDirectory),
                UseDescriptionForTitle = true,
            };
            if (dlg.ShowDialog(_overlay) == DialogResult.OK) res = dlg.SelectedPath;
        }
        if (_overlay.InvokeRequired) _overlay.Invoke(Run);
        else Run();
        return res;
    }

    private string? PickGgufOnUiThread()
    {
        string? res = null;
        void Run()
        {
            using var dlg = new OpenFileDialog
            {
                Title = "Load local GGUF model (pick split-1 for multi-part GGUF)",
                Filter = "GGUF Models (*.gguf)|*.gguf|All Files (*.*)|*.*",
                InitialDirectory = Directory.Exists(_settings.ModelsDir) ? _settings.ModelsDir : AppContext.BaseDirectory,
            };
            if (dlg.ShowDialog(_overlay) == DialogResult.OK) res = dlg.FileName;
        }
        if (_overlay.InvokeRequired) _overlay.Invoke(Run);
        else Run();
        return res;
    }

    private void SaveJsonOnUiThread(string suggestedFileName, string jsonContent)
    {
        void Run()
        {
            using var dlg = new SaveFileDialog
            {
                Title = "Save Benchmark Report JSON",
                Filter = "JSON Files (*.json)|*.json",
                FileName = suggestedFileName,
            };
            if (dlg.ShowDialog(_overlay) == DialogResult.OK)
            {
                File.WriteAllText(dlg.FileName, jsonContent);
            }
        }
        if (_overlay.InvokeRequired) _overlay.Invoke(Run);
        else Run();
    }

    private void CopyTextOnUiThread(string text)
    {
        void Run()
        {
            try { Clipboard.SetText(text); } catch { }
        }
        if (_overlay.InvokeRequired) _overlay.Invoke(Run);
        else Run();
    }

    private void ExitAppOnUiThread()
    {
        if (_overlay.InvokeRequired) _overlay.BeginInvoke(ExitApp);
        else ExitApp();
    }

    private void ExitApp()
    {
        _notifyIcon.Visible = false;
        ExitThread();
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _engine.TelemetryChanged -= OnTelemetryChanged;
            _chat.Dispose();
            _bridge.Dispose();
            _engine.Dispose();
            _overlay.Dispose();
            _notifyIcon.Visible = false;
            _notifyIcon.Dispose();
            _arcIcon.Dispose();
        }
        base.Dispose(disposing);
    }
}
