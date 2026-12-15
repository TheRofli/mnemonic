using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Runtime.InteropServices;

namespace Mnemonic.App.Tray;

public static class TrayIconFactory
{
    public static Icon CreateArcIcon()
    {
        try
        {
            string pngPath = Path.Combine(AppContext.BaseDirectory, "wwwroot", "icons", "mnemonic-safe.png");
            if (File.Exists(pngPath))
            {
                using var src = Image.FromFile(pngPath);
                using var resized = new Bitmap(32, 32, System.Drawing.Imaging.PixelFormat.Format32bppArgb);
                using (var g = Graphics.FromImage(resized))
                {
                    g.Clear(Color.Transparent);
                    g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                    g.SmoothingMode = SmoothingMode.HighQuality;
                    g.DrawImage(src, 0, 0, 32, 32);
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

        using var bmp = new Bitmap(32, 32);
        using (var g = Graphics.FromImage(bmp))
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Color.Transparent);

            // Clean fallback blue-green glass triquetra crystal emblem
            using var ringPen = new Pen(Color.FromArgb(0x2E, 0xE6, 0xC5), 2.4f);
            g.DrawEllipse(ringPen, 7f, 3f, 18f, 18f);
            g.DrawEllipse(ringPen, 3f, 11f, 18f, 18f);
            g.DrawEllipse(ringPen, 11f, 11f, 18f, 18f);
            using var coreBr = new SolidBrush(Color.FromArgb(0xA6, 0xFF, 0xF0));
            g.FillPolygon(coreBr, new[] { new PointF(16, 11), new PointF(20, 16), new PointF(16, 21), new PointF(12, 16) });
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

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool DestroyIcon(IntPtr hIcon);
}
