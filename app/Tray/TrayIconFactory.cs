using System.Drawing.Drawing2D;
using System.Runtime.InteropServices;

namespace Mnemonic.App.Tray;

public static class TrayIconFactory
{
    public static Icon CreateArcIcon() => CreateArcIcon(32, overload: false);

    public static Icon CreateArcIcon(int size, bool overload = false)
    {
        int px = Math.Clamp(size, 16, 256);
        try
        {
            string iconFile = overload ? "mnemonic-overload.png" : "mnemonic-safe.png";
            string pngPath = Path.Combine(AppContext.BaseDirectory, "wwwroot", "icons", iconFile);
            if (!File.Exists(pngPath))
            {
                pngPath = Path.Combine(AppContext.BaseDirectory, "wwwroot", "icons", "mnemonic-safe.png");
            }
            if (File.Exists(pngPath))
            {
                using var src = Image.FromFile(pngPath);
                using var resized = new Bitmap(px, px, System.Drawing.Imaging.PixelFormat.Format32bppArgb);
                using (var g = Graphics.FromImage(resized))
                {
                    g.Clear(Color.Transparent);
                    g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                    g.SmoothingMode = SmoothingMode.HighQuality;
                    g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                    g.DrawImage(src, 0, 0, px, px);
                }
                IntPtr hPngIcon = resized.GetHicon();
                try
                {
                    using var tmpPng = Icon.FromHandle(hPngIcon);
                    return (Icon)tmpPng.Clone();
                }
                finally
                {
                    DestroyIcon(hPngIcon);
                }
            }
        }
        catch { }

        using var bmp = new Bitmap(px, px);
        using (var g = Graphics.FromImage(bmp))
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Color.Transparent);

            float s = px / 32f;
            var ringCol = overload ? Color.FromArgb(0xFF, 0x52, 0x5E) : Color.FromArgb(0x2E, 0xE6, 0xC5);
            var coreCol = overload ? Color.FromArgb(0xFF, 0xD0, 0x99) : Color.FromArgb(0xA6, 0xFF, 0xF0);
            using var ringPen = new Pen(ringCol, 2.4f * s);
            g.DrawEllipse(ringPen, 7f * s, 3f * s, 18f * s, 18f * s);
            g.DrawEllipse(ringPen, 3f * s, 11f * s, 18f * s, 18f * s);
            g.DrawEllipse(ringPen, 11f * s, 11f * s, 18f * s, 18f * s);
            using var coreBr = new SolidBrush(coreCol);
            g.FillPolygon(coreBr, new[]
            {
                new PointF(16f * s, 11f * s),
                new PointF(20f * s, 16f * s),
                new PointF(16f * s, 21f * s),
                new PointF(12f * s, 16f * s),
            });
        }

        IntPtr hIcon = bmp.GetHicon();
        try
        {
            using var tmp = Icon.FromHandle(hIcon);
            return (Icon)tmp.Clone();
        }
        finally
        {
            DestroyIcon(hIcon);
        }
    }

    /// <summary>
    /// Runs once per app version upgrade so Windows Explorer immediately invalidates its cached .exe / .lnk icon
    /// on the Desktop, Start Menu, and Taskbar without restarting explorer.exe.
    /// </summary>
    public static void RefreshWindowsShellIconCacheIfVersionChanged(string appVersion)
    {
        try
        {
            string dir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "mnemonic");
            string marker = Path.Combine(dir, "last_icon_ver.txt");
            if (File.Exists(marker) && string.Equals(File.ReadAllText(marker).Trim(), appVersion, StringComparison.Ordinal))
            {
                return;
            }

            Directory.CreateDirectory(dir);
            File.WriteAllText(marker, appVersion);

            string? exePath = Environment.ProcessPath;
            if (!string.IsNullOrWhiteSpace(exePath) && File.Exists(exePath))
            {
                SHChangeNotify(SHCNE_UPDATEITEM, SHCNF_PATHW | SHCNF_FLUSHNOWAIT, exePath, null);
            }

            string desktopLnk = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "mnemonic.lnk");
            if (File.Exists(desktopLnk))
            {
                SHChangeNotify(SHCNE_UPDATEITEM, SHCNF_PATHW | SHCNF_FLUSHNOWAIT, desktopLnk, null);
            }

            string startLnk = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "mnemonic.lnk");
            if (File.Exists(startLnk))
            {
                SHChangeNotify(SHCNE_UPDATEITEM, SHCNF_PATHW | SHCNF_FLUSHNOWAIT, startLnk, null);
            }

            SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST | SHCNF_FLUSHNOWAIT, IntPtr.Zero, IntPtr.Zero);
        }
        catch { }
    }

    private const uint SHCNE_UPDATEITEM = 0x00002000;
    private const uint SHCNE_ASSOCCHANGED = 0x08000000;
    private const uint SHCNF_IDLIST = 0x0000;
    private const uint SHCNF_PATHW = 0x0005;
    private const uint SHCNF_FLUSHNOWAIT = 0x2000;

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool DestroyIcon(IntPtr hIcon);

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    private static extern void SHChangeNotify(uint wEventId, uint uFlags, string? dwItem1, string? dwItem2);

    [DllImport("shell32.dll")]
    private static extern void SHChangeNotify(uint wEventId, uint uFlags, IntPtr dwItem1, IntPtr dwItem2);
}
