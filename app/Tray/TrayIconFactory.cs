using System.Drawing.Drawing2D;
using System.Drawing.Text;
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
            g.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
            g.Clear(Color.FromArgb(0x10, 0x10, 0x14));

            using var framePen = new Pen(Color.FromArgb(0x36, 0x34, 0x45), 1.5f);
            g.DrawRectangle(framePen, 1f, 1f, 29f, 29f);

            // Minimalist lowercase 'm' in warm cream + stepped 3-color retro underline
            using var font = new Font("Segoe UI", 16f, FontStyle.Bold, GraphicsUnit.Pixel);
            using var creamBr = new SolidBrush(Color.FromArgb(0xEA, 0xE5, 0xD9));
            using var sf = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
            g.DrawString("m", font, creamBr, new RectangleF(0f, 1f, 32f, 21f), sf);

            using var brTeal = new SolidBrush(Color.FromArgb(0x2E, 0xE6, 0xC5));
            using var brAmber = new SolidBrush(Color.FromArgb(0xFF, 0xB8, 0x00));
            using var brVerm = new SolidBrush(Color.FromArgb(0xFF, 0x57, 0x22));
            g.FillRectangle(brTeal, 4f, 23f, 11f, 3.5f);
            g.FillRectangle(brAmber, 16f, 23f, 7f, 3.5f);
            g.FillRectangle(brVerm, 24f, 23f, 4f, 3.5f);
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
