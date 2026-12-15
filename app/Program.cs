using System.Runtime.InteropServices;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;

namespace Mnemonic.App;

internal static class Program
{
    private const string MutexName = @"Global\MnemonicDesktopApp_SingleInstance";
    private const int HWND_BROADCAST = 0xFFFF;

    [STAThread]
    private static void Main(string[] args)
    {
        uint wakeMsg = RegisterWindowMessageW("MNEMONIC_WAKE_OVERLAY");
        using var singleInstance = new Mutex(initiallyOwned: true, MutexName, out bool createdNew);
        if (!createdNew)
        {
            PostMessageW((IntPtr)HWND_BROADCAST, wakeMsg, IntPtr.Zero, IntPtr.Zero);
            return;
        }

        ApplicationConfiguration.Initialize();
        TrayIconFactory.RefreshWindowsShellIconCacheIfVersionChanged(AppSettings.AppVersion);

        string appDir = AppContext.BaseDirectory;
        string wwwrootDir = Path.Combine(appDir, "wwwroot");
        string engineDir = ResolveEngineDir(appDir);
        var extraRoots = ResolveExtraModelRoots(appDir);

        string settingsPath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "mnemonic", "settings.json");

        bool settingsExisted = File.Exists(settingsPath);
        var settings = AppSettings.Load(settingsPath);
        if (string.IsNullOrWhiteSpace(settings.ModelsDir))
        {
            if (!settingsExisted)
            {
                // Fresh user: suggest clean D:\mnemonic-models (if fixed D: exists) without hiding the First-Run Setup Wizard
                settings.ModelsDir = AppSettings.SuggestedDefaultModelsDir();
            }
            else
            {
                settings.ModelsDir = extraRoots.Count > 0 ? extraRoots[0] : AppSettings.SuggestedDefaultModelsDir();
                try { Directory.CreateDirectory(settings.ModelsDir); } catch { }
                settings.Save(settingsPath);
            }
        }

        bool showOnStart = args.Any(a => a.Equals("--show", StringComparison.OrdinalIgnoreCase));
        using var trayHost = new TrayHost(
            settings, settingsPath, engineDir, wwwrootDir, extraRoots, wakeMsg, showOnStart);

        Application.Run(trayHost);
    }

    private static string ResolveEngineDir(string appDir)
    {
        string packaged = Path.Combine(appDir, "engine");
        if (Directory.Exists(packaged)) return packaged;

        // Walk up to detect dev repo root containing third_party\llama.cpp
        var cur = new DirectoryInfo(appDir);
        for (int i = 0; i < 6 && cur != null; i++, cur = cur.Parent)
        {
            string dev = Path.Combine(cur.FullName, "third_party", "llama.cpp");
            if (Directory.Exists(dev)) return dev;
        }
        return packaged;
    }

    private static List<string> ResolveExtraModelRoots(string appDir)
    {
        var roots = new List<string>();
        var cur = new DirectoryInfo(appDir);
        for (int i = 0; i < 6 && cur != null; i++, cur = cur.Parent)
        {
            string cand = Path.Combine(cur.FullName, "models");
            if (Directory.Exists(cand) && !roots.Contains(cand, StringComparer.OrdinalIgnoreCase))
            {
                roots.Add(cand);
            }
        }
        return roots;
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern uint RegisterWindowMessageW(string lpString);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern bool PostMessageW(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);
}
