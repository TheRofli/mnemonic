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
            g.Clear(Color.FromArgb(0x10, 0x10, 0x14));

            // Retro memory-cartridge chassis frame
            using var framePen = new Pen(Color.FromArgb(0x3E, 0x3C, 0x4E), 1.5f);
            g.DrawRectangle(framePen, 1.5f, 1.5f, 28.5f, 28.5f);

            // Twin magnetic reels (NVMe Teal + Hot RAM Amber)
            using var tealPen = new Pen(Color.FromArgb(0x2E, 0xE6, 0xC5), 2.2f);
            using var amberPen = new Pen(Color.FromArgb(0xFF, 0xB8, 0x00), 2.2f);
            using var creamPen = new Pen(Color.FromArgb(0xEA, 0xE5, 0xD9), 1.4f);

            g.DrawLine(creamPen, 10f, 12f, 22f, 12f);
            g.DrawEllipse(tealPen, 5.5f, 7.5f, 9f, 9f);
            g.DrawEllipse(amberPen, 17.5f, 7.5f, 9f, 9f);

            // Stepped horizontal retro-signal bars (Teal / Amber / Vermilion)
            using var brTeal = new SolidBrush(Color.FromArgb(0x2E, 0xE6, 0xC5));
            using var brAmber = new SolidBrush(Color.FromArgb(0xFF, 0xB8, 0x00));
            using var brVerm = new SolidBrush(Color.FromArgb(0xFF, 0x57, 0x22));
            g.FillRectangle(brTeal, 5f, 21f, 11f, 3.2f);
            g.FillRectangle(brAmber, 17f, 21f, 6.5f, 3.2f);
            g.FillRectangle(brVerm, 24.5f, 21f, 3.2f, 3.2f);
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
