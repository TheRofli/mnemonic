using System.Runtime.InteropServices;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace Mnemonic.App.Tray;

public sealed class OverlayWindow : Form
{
    public const int DefaultWidth = 980;
    public const int DefaultHeight = 630;

    private readonly string _wwwrootDir;
    private readonly string _userDataDir;
    private readonly System.Windows.Forms.Timer _disposeTimer;
    private Icon _windowSmallIcon;
    private Icon _windowBigIcon;
    private bool _iconOverload;
    private WebView2? _webView;
    private bool _webViewReady;
    private Func<string, Task>? _messageHandler;
    private bool _isCompact = true;
    private bool _positionedOnce;
    private int _minCssWidth = DefaultWidth;
    private int _minCssHeight = DefaultHeight;
    private uint _wakeMessageId;
    private bool _isDraggingWindow;
    private long _dpiSuppressUntilTick;
    private readonly List<string> _dragDeferredMessages = new();
    // v9.0: once the user resizes, maximizes or goes full screen, the window keeps that size (no auto-fit to the content)
    private bool _userSized;
    private bool _fullScreen;
    private Rectangle _restoreBounds;
    private bool _placementRestored;
    private static readonly string PlacementPath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "mnemonic", "window.json");

    private sealed class SavedPlacement
    {
        public string State { get; set; } = "normal";
        public int X { get; set; }
        public int Y { get; set; }
        public int W { get; set; }
        public int H { get; set; }
        public bool UserSized { get; set; }
    }

    /// <summary>The bounds the window has when it is neither maximized nor full screen.</summary>
    private Rectangle NormalBounds() =>
        _fullScreen ? (_restoreBounds.IsEmpty ? Bounds : _restoreBounds)
        : WindowState == FormWindowState.Normal ? Bounds : RestoreBounds;

    /// <summary>Remember size, place and state, so a restart or an update opens the window as it was left.</summary>
    public void SavePlacement()
    {
        try
        {
            if (!IsHandleCreated || WindowState == FormWindowState.Minimized) return;
            var r = NormalBounds();
            if (r.Width < 200 || r.Height < 200) return;
            var p = new SavedPlacement
            {
                State = _fullScreen ? "fullscreen" : WindowState == FormWindowState.Maximized ? "maximized" : "normal",
                X = r.X, Y = r.Y, W = r.Width, H = r.Height, UserSized = _userSized,
            };
            Directory.CreateDirectory(Path.GetDirectoryName(PlacementPath)!);
            File.WriteAllText(PlacementPath, System.Text.Json.JsonSerializer.Serialize(p));
        }
        catch { }
    }

    private bool RestoreSavedPlacement()
    {
        try
        {
            if (!File.Exists(PlacementPath)) return false;
            var p = System.Text.Json.JsonSerializer.Deserialize<SavedPlacement>(File.ReadAllText(PlacementPath));
            if (p == null || p.W < 200 || p.H < 200) return false;
            var r = new Rectangle(p.X, p.Y, p.W, p.H);
            // only where a monitor still shows a good part of it
            var screen = Screen.AllScreens.FirstOrDefault(s =>
            {
                var i = Rectangle.Intersect(s.WorkingArea, r);
                return i.Width >= 200 && i.Height >= 150;
            });
            if (screen == null) return false;
            _positionedOnce = true;
            _userSized = p.UserSized || p.State != "normal";
            if (_userSized) Bounds = r;
            else Location = r.Location;
            if (p.State == "maximized")
            {
                MaximizedBounds = screen.WorkingArea;
                WindowState = FormWindowState.Maximized;
            }
            else if (p.State == "fullscreen")
            {
                _restoreBounds = r;
                _fullScreen = true;
                Bounds = screen.Bounds;
            }
            ApplyCornerPreference();
            PostSizeState();
            return true;
        }
        catch { return false; }
    }

    /// <summary>Rounded corners for a window on the desktop, square ones when it fills the screen.</summary>
    private void ApplyCornerPreference()
    {
        if (!IsHandleCreated) return;
        try
        {
            int pref = _fullScreen || WindowState == FormWindowState.Maximized ? DWMWCP_DONOTROUND : DWMWCP_ROUND;
            _ = DwmSetWindowAttribute(Handle, DWMWA_WINDOW_CORNER_PREFERENCE, ref pref, sizeof(int));
        }
        catch { }
    }

    public OverlayWindow(string wwwrootDir, uint wakeMessageId)
    {
        _wwwrootDir = wwwrootDir;
        _wakeMessageId = wakeMessageId;
        _userDataDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "mnemonic", "webview2");

        Text = "mnemonic";
        AutoScaleMode = AutoScaleMode.None;
        FormBorderStyle = FormBorderStyle.None;
        ShowInTaskbar = true;
        _windowSmallIcon = TrayIconFactory.CreateArcIcon(32, overload: false);
        _windowBigIcon = TrayIconFactory.CreateArcIcon(64, overload: false);
        Icon = _windowSmallIcon;
        StartPosition = FormStartPosition.Manual;
        BackColor = Color.FromArgb(0x07, 0x07, 0x0B);
        Size = new Size(DefaultWidth, DefaultHeight);
        Padding = new Padding(1); // Crisp 1px ARC border painted in OnPaint
        DoubleBuffered = true;
        KeyPreview = true;

        _disposeTimer = new System.Windows.Forms.Timer { Interval = 5000 };
        _disposeTimer.Tick += (_, _) =>
        {
            _disposeTimer.Stop();
            if (!Visible)
            {
                DisposeWebView();
            }
        };
    }

    public void AttachBridge(Func<string, Task> onMessage) => _messageHandler = onMessage;

    public void SetOverloadIcon(bool overload)
    {
        if (InvokeRequired)
        {
            try { BeginInvoke(() => SetOverloadIcon(overload)); } catch { }
            return;
        }
        if (_iconOverload == overload) return;
        _iconOverload = overload;
        var nextSmall = TrayIconFactory.CreateArcIcon(32, overload);
        var nextBig = TrayIconFactory.CreateArcIcon(64, overload);
        var oldSmall = _windowSmallIcon;
        var oldBig = _windowBigIcon;
        _windowSmallIcon = nextSmall;
        _windowBigIcon = nextBig;
        Icon = _windowSmallIcon;
        ApplyWindowTaskbarIcons();
        oldSmall.Dispose();
        oldBig.Dispose();
    }

    public async void ShowPanel(string? tab = null)
    {
        _disposeTimer.Stop();

        // Restore minimized state BEFORE sizing/clamping so Windows' (-32000,-32000) minimized bounds never jump the window!
        if (!Visible) Show();
        if (WindowState == FormWindowState.Minimized)
        {
            WindowState = FormWindowState.Normal;
        }

        // v9.3.1: the first time, come back as the window was left (size, place, maximized or full screen)
        if (!_placementRestored)
        {
            _placementRestored = true;
            RestoreSavedPlacement();
        }

        bool wantChat = string.Equals(tab, "chat", StringComparison.OrdinalIgnoreCase);
        ApplySizeMode(!wantChat, force: true);

        if (!_positionedOnce)
        {
            PositionNearTray();
            _positionedOnce = true;
        }
        else if (WindowState == FormWindowState.Normal && !_fullScreen)
        {
            ClampToScreen();
        }

        ApplyWindowTaskbarIcons();
        BringToFront();
        Activate();

        await EnsureWebViewAsync().ConfigureAwait(true);
        if (_webViewReady && !string.IsNullOrWhiteSpace(tab))
        {
            PostJson($"{{\"event\":\"switch_tab\",\"tab\":\"{tab}\"}}");
        }
    }

    public void MinimizeToTaskbar()
    {
        WindowState = FormWindowState.Minimized;
    }

    public void HideToTray()
    {
        SavePlacement();
        Hide();
        _disposeTimer.Stop();
        _disposeTimer.Start(); // 5s grace window -> completely disposes WebView2 (~15-25 MB idle RAM!)
    }

    public int GetEffectiveDpi()
    {
        try
        {
            if (IsHandleCreated)
            {
                // Prefer the monitor that owns the majority of the window (handles mixed-DPI multi-monitor drags accurately!)
                IntPtr hmonWin = MonitorFromWindow(Handle, MONITOR_DEFAULTTONEAREST);
                if (hmonWin != IntPtr.Zero && GetDpiForMonitor(hmonWin, MDT_EFFECTIVE_DPI, out uint mdx, out _) == 0 && mdx >= 96 && mdx <= 480)
                {
                    return (int)mdx;
                }
                uint wdpi = GetDpiForWindow(Handle);
                if (wdpi >= 96 && wdpi <= 480) return (int)wdpi;
            }
            var pt = Location.IsEmpty ? Cursor.Position : new Point(Location.X + Width / 2, Location.Y + Height / 2);
            IntPtr hmon = MonitorFromPoint(new POINT { X = pt.X, Y = pt.Y }, MONITOR_DEFAULTTONEAREST);
            if (hmon != IntPtr.Zero && GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, out uint dx, out _) == 0 && dx >= 96 && dx <= 480)
            {
                return (int)dx;
            }
        }
        catch { }
        return Math.Max(96, DeviceDpi);
    }

    public static Size ComputeScaledSize(bool compact, int dpi, Rectangle workingArea, int cssWidth = DefaultWidth, int cssHeight = DefaultHeight)
    {
        _ = compact; // v8.0.2: unified DPI-accurate size across all 5 tabs (zero tab-switch jump!)
        double scale = Math.Max(1.0, dpi / 96.0);
        int baseW = Math.Clamp(cssWidth, DefaultWidth, 1360);
        int baseH = Math.Clamp(cssHeight, DefaultHeight, 860);
        int targetW = (int)Math.Round(baseW * scale);
        int targetH = (int)Math.Round(baseH * scale);
        return new Size(
            Math.Min(targetW, Math.Max(360, workingArea.Width - 24)),
            Math.Min(targetH, Math.Max(420, workingArea.Height - 24)));
    }

    public void EnsureMinimumCssSize(int requiredCssW, int requiredCssH)
    {
        if (InvokeRequired)
        {
            try { BeginInvoke(() => EnsureMinimumCssSize(requiredCssW, requiredCssH)); } catch { }
            return;
        }
        if (_isDraggingWindow || _userSized || Environment.TickCount64 < _dpiSuppressUntilTick) return;
        int nextW = Math.Clamp(Math.Max(_minCssWidth, requiredCssW), DefaultWidth, 1180);
        int nextH = Math.Clamp(Math.Max(_minCssHeight, requiredCssH), DefaultHeight, 760);
        if (nextW == _minCssWidth && nextH == _minCssHeight) return;
        _minCssWidth = nextW;
        _minCssHeight = nextH;
        ApplySizeMode(_isCompact, force: true);
    }

    public void ApplySizeMode(bool compact, bool force = false)
    {
        if (_userSized || _fullScreen || WindowState == FormWindowState.Maximized)
        {
            _isCompact = compact;
            return;
        }
        var screen = IsHandleCreated ? Screen.FromControl(this) : Screen.FromPoint(Location.IsEmpty ? Cursor.Position : Location);
        var wa = screen.WorkingArea;
        int dpi = GetEffectiveDpi();
        var scaled = ComputeScaledSize(compact, dpi, wa, _minCssWidth, _minCssHeight);
        if (!force && _isCompact == compact && Size == scaled) return;
        _isCompact = compact;
        int rightEdge = _positionedOnce ? Right : wa.Right - 14;
        int bottomEdge = _positionedOnce ? Bottom : wa.Bottom - 14;
        int newX = Math.Clamp(rightEdge - scaled.Width, wa.Left + 8, Math.Max(wa.Left + 8, wa.Right - scaled.Width - 8));
        int newY = Math.Clamp(bottomEdge - scaled.Height, wa.Top + 8, Math.Max(wa.Top + 8, wa.Bottom - scaled.Height - 8));
        // Single atomic SetWindowPos prevents double-move right-then-left jump!
        Bounds = new Rectangle(newX, newY, scaled.Width, scaled.Height);
    }

    private void SyncSizeToCurrentMonitor()
    {
        if (IsDisposed || !Visible || WindowState != FormWindowState.Normal || _userSized || _fullScreen) return;
        var wa = Screen.FromControl(this).WorkingArea;
        int dpi = GetEffectiveDpi();
        var scaled = ComputeScaledSize(_isCompact, dpi, wa, _minCssWidth, _minCssHeight);
        if (Size == scaled) return;
        // Keep current top-left anchor while clamping cleanly inside the destination monitor's working area
        int x = Math.Clamp(Location.X, wa.Left + 8, Math.Max(wa.Left + 8, wa.Right - scaled.Width - 8));
        int y = Math.Clamp(Location.Y, wa.Top + 8, Math.Max(wa.Top + 8, wa.Bottom - scaled.Height - 8));
        _dpiSuppressUntilTick = Environment.TickCount64 + 350;
        SetWindowPos(Handle, IntPtr.Zero, x, y, scaled.Width, scaled.Height, SWP_NOZORDER | SWP_NOACTIVATE);
    }

    public void BeginWindowDrag()
    {
        if (InvokeRequired)
        {
            BeginInvoke(BeginWindowDrag);
            return;
        }
        _isDraggingWindow = true;
        try
        {
            ReleaseCapture();
            SendMessage(Handle, WM_NCLBUTTONDOWN, (IntPtr)HTCAPTION, IntPtr.Zero);
        }
        finally
        {
            _isDraggingWindow = false;
            SavePlacement();
            // After dropping across mixed-DPI monitors (e.g. 125% 1440p <-> 100% 1080p), snap cleanly to exact DPI size!
            SyncSizeToCurrentMonitor();
            FlushDragDeferredMessages();
        }
    }

    /// <summary>Resize from an edge or corner the page reports ("l", "r", "t", "b", "tl", "tr", "bl", "br").</summary>
    public void BeginWindowResize(string edge)
    {
        if (InvokeRequired)
        {
            BeginInvoke(() => BeginWindowResize(edge));
            return;
        }
        if (_fullScreen || WindowState != FormWindowState.Normal) return;
        int ht = edge switch
        {
            "l" => HTLEFT, "r" => HTRIGHT, "t" => HTTOP, "b" => HTBOTTOM,
            "tl" => HTTOPLEFT, "tr" => HTTOPRIGHT, "bl" => HTBOTTOMLEFT, "br" => HTBOTTOMRIGHT,
            _ => 0,
        };
        if (ht == 0) return;
        _userSized = true;
        _isDraggingWindow = true;
        try
        {
            ReleaseCapture();
            SendMessage(Handle, WM_NCLBUTTONDOWN, (IntPtr)ht, IntPtr.Zero);
        }
        finally
        {
            _isDraggingWindow = false;
            FlushDragDeferredMessages();
            PostSizeState();
        }
    }

    /// <summary>Maximize to the working area (the taskbar stays visible) or restore.</summary>
    public void ToggleMaximize()
    {
        if (InvokeRequired)
        {
            BeginInvoke(ToggleMaximize);
            return;
        }
        if (_fullScreen) { ToggleFullScreen(); return; }
        if (WindowState == FormWindowState.Maximized)
        {
            WindowState = FormWindowState.Normal;
        }
        else
        {
            MaximizedBounds = Screen.FromControl(this).WorkingArea;
            _userSized = true;
            WindowState = FormWindowState.Maximized;
        }
        PostSizeState();
    }

    /// <summary>F11: the whole monitor, taskbar included; again to come back.</summary>
    public void ToggleFullScreen()
    {
        if (InvokeRequired)
        {
            BeginInvoke(ToggleFullScreen);
            return;
        }
        if (!_fullScreen)
        {
            if (WindowState == FormWindowState.Maximized) WindowState = FormWindowState.Normal;
            _restoreBounds = Bounds;
            _fullScreen = true;
            _userSized = true;
            Bounds = Screen.FromControl(this).Bounds;
            TopMost = false;
        }
        else
        {
            _fullScreen = false;
            Bounds = _restoreBounds.IsEmpty ? Bounds : _restoreBounds;
            ClampToScreen();
        }
        PostSizeState();
    }

    private void PostSizeState()
    {
        ApplyCornerPreference();
        SavePlacement();
        string st = _fullScreen ? "fullscreen" : WindowState == FormWindowState.Maximized ? "maximized" : "normal";
        PostJson($"{{\"event\":\"window_state\",\"state\":\"{st}\"}}");
    }

    public void PostJson(string json)
    {
        if (IsDisposed) return;
        if (InvokeRequired)
        {
            try { BeginInvoke(() => PostJson(json)); } catch { }
            return;
        }
        if (_isDraggingWindow)
        {
            // Keep Win32 modal window drag 100% stutter-free: defer WebView2 COM pushes until mouse release
            if (_dragDeferredMessages.Count < 256)
            {
                _dragDeferredMessages.Add(json);
            }
            return;
        }
        if (_webViewReady && _webView?.CoreWebView2 != null)
        {
            try { _webView.CoreWebView2.PostWebMessageAsString(json); } catch { }
        }
    }

    private void FlushDragDeferredMessages()
    {
        if (_dragDeferredMessages.Count == 0 || IsDisposed || !_webViewReady || _webView?.CoreWebView2 == null)
        {
            _dragDeferredMessages.Clear();
            return;
        }
        var batch = _dragDeferredMessages.ToArray();
        _dragDeferredMessages.Clear();
        foreach (string msg in batch)
        {
            try { _webView.CoreWebView2.PostWebMessageAsString(msg); } catch { }
        }
    }

    private async Task EnsureWebViewAsync()
    {
        if (_webView != null && !_webView.IsDisposed) return;

        _webViewReady = false;
        var wv = new WebView2
        {
            Dock = DockStyle.Fill,
            DefaultBackgroundColor = Color.FromArgb(0x07, 0x07, 0x0B),
        };
        Controls.Add(wv);
        _webView = wv;

        try
        {
            Directory.CreateDirectory(_userDataDir);
            var env = await CoreWebView2Environment.CreateAsync(null, _userDataDir).ConfigureAwait(true);
            if (wv.IsDisposed) return;
            await wv.EnsureCoreWebView2Async(env).ConfigureAwait(true);
            if (wv.IsDisposed || wv.CoreWebView2 == null) return;

            var settings = wv.CoreWebView2.Settings;
            settings.AreDefaultContextMenusEnabled = false;
            settings.AreDevToolsEnabled = false;
            settings.IsStatusBarEnabled = false;
            settings.IsZoomControlEnabled = false;

            wv.CoreWebView2.SetVirtualHostNameToFolderMapping(
                "mnemonic.local", _wwwrootDir, CoreWebView2HostResourceAccessKind.Allow);

            wv.CoreWebView2.WebMessageReceived += (_, e) =>
            {
                string raw = e.TryGetWebMessageAsString();
                if (_messageHandler != null && !string.IsNullOrEmpty(raw))
                {
                    _ = _messageHandler(raw);
                }
            };

            _webViewReady = true;
            // Cache-busting query string guarantees WebView2 never serves stale HTML/CSS/JS after an in-place upgrade
            wv.CoreWebView2.Navigate($"https://mnemonic.local/index.html?v={Uri.EscapeDataString(Core.AppSettings.AppVersion)}");
        }
        catch (Exception ex)
        {
            // Clean up broken WebView2 control so subsequent ShowPanel calls can retry cleanly!
            DisposeWebView();
            MessageBox.Show(
                $"WebView2 initialization failed: {ex.Message}\nEnsure Microsoft Edge WebView2 Runtime is installed.",
                "mnemonic", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private void DisposeWebView()
    {
        _webViewReady = false;
        if (_webView == null) return;
        try
        {
            Controls.Remove(_webView);
            _webView.Dispose();
        }
        catch { }
        _webView = null;
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Optimized, blocking: false);
    }

    private void ApplyWindowTaskbarIcons()
    {
        if (!IsHandleCreated) return;
        try
        {
            SendMessage(Handle, WM_SETICON, (IntPtr)ICON_BIG, _windowBigIcon.Handle);
            SendMessage(Handle, WM_SETICON, (IntPtr)ICON_SMALL, _windowSmallIcon.Handle);
        }
        catch { }
    }

    private void PositionNearTray()
    {
        var wa = Screen.PrimaryScreen?.WorkingArea ?? new Rectangle(0, 0, 1920, 1040);
        int x = wa.Right - Width - 14;
        int y = wa.Bottom - Height - 14;
        Location = new Point(Math.Max(wa.Left + 8, x), Math.Max(wa.Top + 8, y));
    }

    private void ClampToScreen()
    {
        var wa = (IsHandleCreated ? Screen.FromControl(this) : Screen.FromPoint(Location)).WorkingArea;
        int x = Math.Clamp(Location.X, wa.Left + 8, Math.Max(wa.Left + 8, wa.Right - Width - 8));
        int y = Math.Clamp(Location.Y, wa.Top + 8, Math.Max(wa.Top + 8, wa.Bottom - Height - 8));
        Location = new Point(x, y);
    }

    protected override CreateParams CreateParams
    {
        get
        {
            var cp = base.CreateParams;
            // Native Windows taskbar click-to-minimize / restore toggle on a frameless window
            cp.Style |= WS_MINIMIZEBOX | WS_SYSMENU;
            return cp;
        }
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        ApplyWindowTaskbarIcons();
        ApplyCornerPreference();
    }

    protected override void OnDpiChanged(DpiChangedEventArgs e)
    {
        base.OnDpiChanged(e);
        if (!Visible || WindowState != FormWindowState.Normal || _fullScreen) return;
        if (_userSized)
        {
            var r = e.SuggestedRectangle;
            SetWindowPos(Handle, IntPtr.Zero, r.Left, r.Top, r.Width, r.Height, SWP_NOZORDER | SWP_NOACTIVATE);
            return;
        }
        // Apply exact DPI-scaled bounds synchronously using Windows' authoritative e.DeviceDpiNew & SuggestedRectangle!
        _dpiSuppressUntilTick = Environment.TickCount64 + 350;
        var wa = Screen.FromRectangle(e.SuggestedRectangle).WorkingArea;
        var target = ComputeScaledSize(_isCompact, e.DeviceDpiNew, wa, _minCssWidth, _minCssHeight);
        SetWindowPos(
            Handle, IntPtr.Zero,
            e.SuggestedRectangle.Left, e.SuggestedRectangle.Top,
            target.Width, target.Height,
            SWP_NOZORDER | SWP_NOACTIVATE);
    }

    protected override void OnKeyDown(KeyEventArgs e)
    {
        if (e.KeyCode == Keys.F11)
        {
            ToggleFullScreen();
            e.Handled = true;
            return;
        }
        base.OnKeyDown(e);
    }

    protected override void OnResize(EventArgs e)
    {
        base.OnResize(e);
        ApplyCornerPreference();
        // a minimum the layout is drawn for: 980 x 630 CSS px
        double s = Math.Max(1.0, GetEffectiveDpi() / 96.0);
        var min = new Size((int)(DefaultWidth * s * 0.9), (int)(DefaultHeight * s * 0.9));
        if (MinimumSize != min) MinimumSize = min;
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        using var pen = new Pen(Color.FromArgb(0x2B, 0x29, 0x35), 1f);
        e.Graphics.DrawRectangle(pen, 0, 0, Width - 1, Height - 1);
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        SavePlacement();
        if (e.CloseReason == CloseReason.UserClosing)
        {
            e.Cancel = true;
            HideToTray();
            return;
        }
        base.OnFormClosing(e);
    }

    protected override void WndProc(ref Message m)
    {
        if (_wakeMessageId != 0 && m.Msg == (int)_wakeMessageId)
        {
            ShowPanel("ctrl");
            return;
        }
        base.WndProc(ref m);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _disposeTimer.Stop();
            _disposeTimer.Dispose();
            DisposeWebView();
            _windowSmallIcon.Dispose();
            _windowBigIcon.Dispose();
        }
        base.Dispose(disposing);
    }

    private const int WM_SETICON = 0x0080;
    private const int ICON_SMALL = 0;
    private const int ICON_BIG = 1;
    private const int WM_NCLBUTTONDOWN = 0xA1;
    private const int HTCAPTION = 0x2;
    private const int HTLEFT = 10, HTRIGHT = 11, HTTOP = 12, HTTOPLEFT = 13, HTTOPRIGHT = 14, HTBOTTOM = 15, HTBOTTOMLEFT = 16, HTBOTTOMRIGHT = 17;
    private const int WS_MINIMIZEBOX = 0x00020000;
    private const int WS_SYSMENU = 0x00080000;
    private const int DWMWA_WINDOW_CORNER_PREFERENCE = 33;
    private const int DWMWCP_ROUND = 2;
    private const int DWMWCP_DONOTROUND = 1;
    private const uint MONITOR_DEFAULTTONEAREST = 2;
    private const int MDT_EFFECTIVE_DPI = 0;
    private const uint SWP_NOZORDER = 0x0004;
    private const uint SWP_NOACTIVATE = 0x0010;

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT { public int X; public int Y; }

    [DllImport("user32.dll")]
    private static extern bool ReleaseCapture();

    [DllImport("user32.dll")]
    private static extern IntPtr SendMessage(IntPtr hWnd, int msg, IntPtr wParam, IntPtr lParam);

    [DllImport("user32.dll")]
    private static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter, int X, int Y, int cx, int cy, uint uFlags);

    [DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(IntPtr hwnd);

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint dwFlags);

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromPoint(POINT pt, uint dwFlags);

    [DllImport("shcore.dll")]
    private static extern int GetDpiForMonitor(IntPtr hmonitor, int dpiType, out uint dpiX, out uint dpiY);

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);
}
