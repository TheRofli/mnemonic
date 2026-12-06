using System.Diagnostics;
using System.Drawing.Drawing2D;
using System.Runtime.InteropServices;

namespace Mnemonic.Installer;

public sealed class SetupForm : Form
{
    private static readonly Color BgObsidian = Color.FromArgb(0x11, 0x10, 0x15);
    private static readonly Color BgPanel = Color.FromArgb(0x18, 0x17, 0x1E);
    private static readonly Color BgSurface = Color.FromArgb(0x21, 0x20, 0x2A);
    private static readonly Color BorderHair = Color.FromArgb(0x2E, 0x2C, 0x3A);
    private static readonly Color InkCream = Color.FromArgb(0xEA, 0xE5, 0xD9);
    private static readonly Color InkMuted = Color.FromArgb(0x9D, 0x98, 0x8C);
    private static readonly Color ArcCyan = Color.FromArgb(0x2E, 0xE6, 0xC5);
    private static readonly Color ArcGreen = Color.FromArgb(0x18, 0xD8, 0x60);
    private static readonly Color ArcYellow = Color.FromArgb(0xFF, 0xB8, 0x00);
    private static readonly Color ArcRed = Color.FromArgb(0xFF, 0x57, 0x22);

    private readonly TextBox _txtDir;
    private readonly Label _lblFree;
    private readonly CheckBox _chkDesktop;
    private readonly CheckBox _chkStart;
    private readonly CheckBox _chkLaunch;
    private readonly CheckBox _chkLicense;
    private readonly Panel _progressTrack;
    private readonly Panel _progressFill;
    private readonly Label _lblStatus;
    private readonly Button _btnInstall;
    private readonly Button _btnBrowse;
    private readonly Button _btnCancel;

    private bool _installing;
    private bool _installed;
    private string _installedExe = "";

    public SetupForm()
    {
        Text = $"mnemonic {InstallerEngine.DisplayVersion} Setup";
        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = BgObsidian;
        ForeColor = InkCream;
        ClientSize = new Size(520, 476);
        DoubleBuffered = true;
        Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);
        Icon = CreateMiniIcon();

        // Titlebar (draggable)
        var titleBar = new Panel
        {
            Dock = DockStyle.Top,
            Height = 44,
            BackColor = Color.FromArgb(0x14, 0x13, 0x19),
            Padding = new Padding(16, 0, 10, 0),
        };
        titleBar.MouseDown += OnDragMouseDown;

        var lblBrand = new Label
        {
            Text = "mnemonic",
            Font = new Font("Bahnschrift", 14f, FontStyle.Bold),
            ForeColor = InkCream,
            AutoSize = true,
            Location = new Point(16, 10),
        };
        lblBrand.MouseDown += OnDragMouseDown;

        var lblVer = new Label
        {
            Text = $"SETUP // {InstallerEngine.DisplayVersion}",
            Font = new Font("Cascadia Mono", 8.5f, FontStyle.Regular),
            ForeColor = InkMuted,
            AutoSize = true,
            Location = new Point(122, 16),
        };
        lblVer.MouseDown += OnDragMouseDown;

        var btnClose = new Button
        {
            Text = "×",
            FlatStyle = FlatStyle.Flat,
            BackColor = BgPanel,
            ForeColor = InkMuted,
            Size = new Size(28, 26),
            Location = new Point(480, 9),
            Font = new Font("Segoe UI", 11f, FontStyle.Bold),
            Cursor = Cursors.Hand,
            TabStop = false,
        };
        btnClose.FlatAppearance.BorderColor = BorderHair;
        btnClose.FlatAppearance.MouseOverBackColor = ArcRed;
        btnClose.Click += (_, _) => { if (!_installing) Close(); };
        titleBar.Controls.AddRange(new Control[] { lblBrand, lblVer, btnClose });

        // 4-color accent bar
        var stripe = new Panel { Dock = DockStyle.Top, Height = 3 };
        stripe.Paint += (_, e) =>
        {
            int w = stripe.Width / 4;
            using var b1 = new SolidBrush(ArcCyan);
            using var b2 = new SolidBrush(ArcGreen);
            using var b3 = new SolidBrush(ArcYellow);
            using var b4 = new SolidBrush(ArcRed);
            e.Graphics.FillRectangle(b1, 0, 0, w, 3);
            e.Graphics.FillRectangle(b2, w, 0, w, 3);
            e.Graphics.FillRectangle(b3, w * 2, 0, w, 3);
            e.Graphics.FillRectangle(b4, w * 3, 0, stripe.Width - w * 3, 3);
        };

        var body = new Panel
        {
            Location = new Point(18, 60),
            Size = new Size(484, 398),
            BackColor = BgObsidian,
        };

        var lblIntro = new Label
        {
            Text = "Pure-CPU + NVMe Direct I/O MoE inference & 256K mneme-kv.\nZero Python · Zero GPU · Zero Electron RAM bloat.",
            ForeColor = InkMuted,
            Font = new Font("Segoe UI", 9.5f),
            Location = new Point(0, 0),
            Size = new Size(484, 38),
        };

        // Install Folder Card
        var cardDir = CreateCard(0, 46, 484, 92);
        var lblDirHead = new Label
        {
            Text = "INSTALL LOCATION (NO ADMIN REQUIRED)",
            Font = new Font("Cascadia Mono", 8f, FontStyle.Bold),
            ForeColor = InkMuted,
            Location = new Point(12, 10),
            AutoSize = true,
        };
        _lblFree = new Label
        {
            Text = "",
            Font = new Font("Cascadia Mono", 8f),
            ForeColor = ArcCyan,
            Location = new Point(350, 10),
            Size = new Size(122, 16),
            TextAlign = ContentAlignment.TopRight,
        };
        _txtDir = new TextBox
        {
            Text = InstallerEngine.SuggestedInstallDir(),
            BackColor = BgObsidian,
            ForeColor = InkCream,
            BorderStyle = BorderStyle.FixedSingle,
            Font = new Font("Cascadia Mono", 9.5f),
            Location = new Point(12, 34),
            Size = new Size(370, 25),
        };
        _txtDir.TextChanged += (_, _) => RefreshDriveFree();

        _btnBrowse = new Button
        {
            Text = "BROWSE",
            FlatStyle = FlatStyle.Flat,
            BackColor = BgSurface,
            ForeColor = InkCream,
            Font = new Font("Cascadia Mono", 8.5f, FontStyle.Bold),
            Location = new Point(390, 33),
            Size = new Size(82, 27),
            Cursor = Cursors.Hand,
        };
        _btnBrowse.FlatAppearance.BorderColor = Color.FromArgb(0x4B, 0x48, 0x5E);
        _btnBrowse.Click += (_, _) =>
        {
            using var dlg = new FolderBrowserDialog
            {
                Description = "Choose install folder for mnemonic",
                SelectedPath = Directory.Exists(_txtDir.Text) ? _txtDir.Text : Path.GetPathRoot(_txtDir.Text) ?? @"C:\",
                UseDescriptionForTitle = true,
            };
            if (dlg.ShowDialog(this) == DialogResult.OK)
            {
                string chosen = dlg.SelectedPath.TrimEnd('\\');
                if (!chosen.EndsWith("mnemonic", StringComparison.OrdinalIgnoreCase))
                {
                    chosen = Path.Combine(chosen, "mnemonic");
                }
                _txtDir.Text = chosen;
            }
        };

        var lblDiskNote = new Label
        {
            Text = "App size ~184 MB. Models folder is selected separately on first launch.",
            ForeColor = Color.FromArgb(0x7C, 0x78, 0x8A),
            Font = new Font("Segoe UI", 8.2f),
            Location = new Point(12, 66),
            AutoSize = true,
        };
        cardDir.Controls.AddRange(new Control[] { lblDirHead, _lblFree, _txtDir, _btnBrowse, lblDiskNote });

        // Options Card
        var cardOpts = CreateCard(0, 148, 484, 88);
        var lblOptsHead = new Label
        {
            Text = "SHORTCUTS & STARTUP",
            Font = new Font("Cascadia Mono", 8f, FontStyle.Bold),
            ForeColor = InkMuted,
            Location = new Point(12, 10),
            AutoSize = true,
        };
        _chkDesktop = new CheckBox { Text = "Create Desktop shortcut", Checked = true, ForeColor = InkCream, Location = new Point(14, 32), AutoSize = true };
        _chkStart = new CheckBox { Text = "Add to Start Menu & Search", Checked = true, ForeColor = InkCream, Location = new Point(222, 32), AutoSize = true };
        _chkLaunch = new CheckBox { Text = "Launch mnemonic right after installation", Checked = true, ForeColor = InkCream, Location = new Point(14, 56), AutoSize = true };
        cardOpts.Controls.AddRange(new Control[] { lblOptsHead, _chkDesktop, _chkStart, _chkLaunch });

        // License Card
        var cardLic = CreateCard(0, 246, 484, 72);
        var lblLicHead = new Label
        {
            Text = "SOURCE-AVAILABLE NON-COMMERCIAL LICENSE (v1.0 · TheRofli)",
            Font = new Font("Cascadia Mono", 8f, FontStyle.Bold),
            ForeColor = ArcYellow,
            Location = new Point(12, 10),
            AutoSize = true,
        };
        _chkLicense = new CheckBox
        {
            Text = "I accept: free for personal, research & custom use; no commercial resale.",
            Checked = true,
            ForeColor = InkCream,
            Font = new Font("Segoe UI", 8.8f),
            Location = new Point(14, 34),
            Size = new Size(458, 28),
        };
        cardLic.Controls.AddRange(new Control[] { lblLicHead, _chkLicense });

        // Progress Bar + Status
        _progressTrack = new Panel
        {
            Location = new Point(0, 328),
            Size = new Size(484, 8),
            BackColor = BgPanel,
        };
        _progressFill = new Panel
        {
            Location = new Point(0, 0),
            Size = new Size(0, 8),
            BackColor = ArcCyan,
        };
        _progressTrack.Controls.Add(_progressFill);

        _lblStatus = new Label
        {
            Text = $"Ready to install mnemonic {InstallerEngine.DisplayVersion}.",
            Font = new Font("Cascadia Mono", 8.5f),
            ForeColor = InkMuted,
            Location = new Point(0, 340),
            Size = new Size(484, 18),
        };

        // Footer Buttons
        _btnInstall = new Button
        {
            Text = "▶  INSTALL mnemonic",
            FlatStyle = FlatStyle.Flat,
            BackColor = InkCream,
            ForeColor = BgObsidian,
            Font = new Font("Cascadia Mono", 9.5f, FontStyle.Bold),
            Location = new Point(0, 362),
            Size = new Size(376, 36),
            Cursor = Cursors.Hand,
        };
        _btnInstall.FlatAppearance.BorderSize = 0;
        _btnInstall.FlatAppearance.MouseOverBackColor = ArcCyan;
        _btnInstall.Click += async (_, _) => await OnPrimaryClickAsync();
        _chkLicense.CheckedChanged += (_, _) => _btnInstall.Enabled = _chkLicense.Checked && !_installing;

        _btnCancel = new Button
        {
            Text = "CANCEL",
            FlatStyle = FlatStyle.Flat,
            BackColor = BgPanel,
            ForeColor = InkMuted,
            Font = new Font("Cascadia Mono", 9f, FontStyle.Bold),
            Location = new Point(386, 362),
            Size = new Size(98, 36),
            Cursor = Cursors.Hand,
        };
        _btnCancel.FlatAppearance.BorderColor = BorderHair;
        _btnCancel.Click += (_, _) => { if (!_installing) Close(); };

        body.Controls.AddRange(new Control[]
        {
            lblIntro, cardDir, cardOpts, cardLic,
            _progressTrack, _lblStatus, _btnInstall, _btnCancel
        });

        Controls.Add(body);
        Controls.Add(stripe);
        Controls.Add(titleBar);

        RefreshDriveFree();
    }

    private Panel CreateCard(int x, int y, int w, int h)
    {
        var p = new Panel
        {
            Location = new Point(x, y),
            Size = new Size(w, h),
            BackColor = BgPanel,
        };
        p.Paint += (_, e) =>
        {
            using var pen = new Pen(BorderHair, 1);
            e.Graphics.DrawRectangle(pen, 0, 0, p.Width - 1, p.Height - 1);
        };
        return p;
    }

    private void RefreshDriveFree()
    {
        double free = InstallerEngine.GetDriveFreeGib(_txtDir.Text);
        string root = "";
        try { root = Path.GetPathRoot(Path.GetFullPath(_txtDir.Text)) ?? ""; } catch { }
        _lblFree.Text = free > 0 ? $"{root} {free:F1} GiB free" : "";
    }

    private async Task OnPrimaryClickAsync()
    {
        if (_installed)
        {
            LaunchInstalledAndClose();
            return;
        }
        if (_installing || !_chkLicense.Checked) return;

        _installing = true;
        _btnInstall.Enabled = false;
        _btnBrowse.Enabled = false;
        _btnCancel.Enabled = false;
        _txtDir.Enabled = false;
        _chkDesktop.Enabled = false;
        _chkStart.Enabled = false;
        _chkLicense.Enabled = false;

        var opts = new InstallOptions(
            _txtDir.Text.Trim(),
            _chkDesktop.Checked,
            _chkStart.Checked,
            _chkLaunch.Checked);

        var progress = new Progress<(int Percent, string Status)>(p =>
        {
            _progressFill.Width = (int)Math.Round(_progressTrack.Width * (Math.Clamp(p.Percent, 0, 100) / 100.0));
            _lblStatus.Text = p.Status;
        });

        try
        {
            await InstallerEngine.InstallAsync(opts, progress, CancellationToken.None);
            _installed = true;
            _installedExe = Path.Combine(Path.GetFullPath(opts.InstallDir), "mnemonic.exe");
            _progressFill.BackColor = ArcGreen;
            _lblStatus.ForeColor = ArcGreen;
            _lblStatus.Text = $"Installed cleanly to {opts.InstallDir}";

            if (opts.LaunchAfterInstall)
            {
                LaunchInstalledAndClose();
                return;
            }

            _btnInstall.Text = "▶  LAUNCH mnemonic";
            _btnInstall.Enabled = true;
            _btnCancel.Text = "CLOSE";
            _btnCancel.Enabled = true;
        }
        catch (Exception ex)
        {
            _progressFill.BackColor = ArcRed;
            _lblStatus.ForeColor = ArcRed;
            _lblStatus.Text = $"Error: {ex.Message}";
            _btnInstall.Enabled = true;
            _btnBrowse.Enabled = true;
            _btnCancel.Enabled = true;
            _txtDir.Enabled = true;
            _chkDesktop.Enabled = true;
            _chkStart.Enabled = true;
            _chkLicense.Enabled = true;
        }
        finally
        {
            _installing = false;
        }
    }

    private void LaunchInstalledAndClose()
    {
        if (File.Exists(_installedExe))
        {
            var psi = new ProcessStartInfo(_installedExe)
            {
                WorkingDirectory = Path.GetDirectoryName(_installedExe) ?? "",
                UseShellExecute = false,
            };
            psi.ArgumentList.Add("--show");
            Process.Start(psi);
        }
        Close();
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        using var pen = new Pen(BorderHair, 1);
        e.Graphics.DrawRectangle(pen, 0, 0, Width - 1, Height - 1);
    }

    private static Icon CreateMiniIcon()
    {
        using var bmp = new Bitmap(32, 32);
        using (var g = Graphics.FromImage(bmp))
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(BgObsidian);
            using var pen = new Pen(ArcCyan, 2);
            g.DrawRectangle(pen, 1, 1, 29, 29);
            using var f = new Font("Bahnschrift", 17f, FontStyle.Bold, GraphicsUnit.Pixel);
            using var br = new SolidBrush(InkCream);
            var sf = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
            g.DrawString("m", f, br, new RectangleF(0, 1, 32, 30), sf);
        }
        IntPtr hIcon = bmp.GetHicon();
        using var tmp = Icon.FromHandle(hIcon);
        var clone = (Icon)tmp.Clone();
        DestroyIcon(hIcon);
        return clone;
    }

    private void OnDragMouseDown(object? sender, MouseEventArgs e)
    {
        if (e.Button != MouseButtons.Left) return;
        ReleaseCapture();
        SendMessage(Handle, 0xA1, (IntPtr)0x2, IntPtr.Zero);
    }

    [DllImport("user32.dll")]
    private static extern bool ReleaseCapture();

    [DllImport("user32.dll")]
    private static extern IntPtr SendMessage(IntPtr hWnd, int msg, IntPtr wParam, IntPtr lParam);

    [DllImport("user32.dll")]
    private static extern bool DestroyIcon(IntPtr hIcon);
}
