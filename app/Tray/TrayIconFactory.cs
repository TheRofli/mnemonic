using System.Drawing.Drawing2D;
using System.Runtime.InteropServices;

namespace Mnemonic.App.Tray;

public static class TrayIconFactory
{
    public static Icon CreateArcIcon()
    {
        using var bmp = new Bitmap(32, 32);
        using (var g = Graphics.FromImage(bmp))
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Color.FromArgb(0x11, 0x10, 0x15));

            // Subtle outer industrial frame
            using var borderPen = new Pen(Color.FromArgb(0x3A, 0x37, 0x47), 1.5f);
            g.DrawRectangle(borderPen, 1, 1, 29, 29);

            // 4 angled ARC Raiders stripes (Cyan, Emerald, Signal Yellow, Crimson Red)
            var colors = new[]
            {
                Color.FromArgb(0x2F, 0xE6, 0xFF),
                Color.FromArgb(0x18, 0xD8, 0x60),
                Color.FromArgb(0xFF, 0xD6, 0x00),
                Color.FromArgb(0xFF, 0x2A, 0x2A),
            };

            float startX = 3.5f;
            float stripeW = 4.6f;
            float slant = 7.5f;
            for (int i = 0; i < colors.Length; i++)
            {
                float x = startX + i * 5.6f;
                var pts = new[]
                {
                    new PointF(x, 4f),
                    new PointF(x + stripeW, 4f),
                    new PointF(x + stripeW + slant, 28f),
                    new PointF(x + slant, 28f),
                };
                using var br = new SolidBrush(colors[i]);
                g.FillPolygon(br, pts);
            }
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
