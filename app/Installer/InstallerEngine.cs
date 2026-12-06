using System.Diagnostics;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32;

namespace Mnemonic.Installer;

public sealed record InstallOptions(
    string InstallDir,
    bool CreateDesktopShortcut,
    bool CreateStartMenuShortcut,
    bool LaunchAfterInstall
);

public static class InstallerEngine
{
    public const string AppVersion = "5.6.0";
    public const string DisplayVersion = "v5.6.0";
    public const string UninstallRegKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\mnemonic";
    public const string PayloadResourceName = "mnemonic.payload.zip";

    public static string SuggestedInstallDir()
    {
        try
        {
            var d = new DriveInfo(@"D:\");
            if (d.IsReady && d.DriveType == DriveType.Fixed && d.AvailableFreeSpace > 500L * 1024 * 1024)
            {
                return @"D:\mnemonic";
            }
        }
        catch { }
        return Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Programs", "mnemonic");
    }

    public static double GetDriveFreeGib(string path)
    {
        try
        {
            string root = Path.GetPathRoot(Path.GetFullPath(path)) ?? @"C:\";
            var di = new DriveInfo(root);
            if (di.IsReady) return Math.Round(di.AvailableFreeSpace / (1024.0 * 1024.0 * 1024.0), 1);
        }
        catch { }
        return 0.0;
    }

    public static void StopRunningMnemonic()
    {
        try
        {
            foreach (var proc in Process.GetProcessesByName("mnemonic"))
            {
                try
                {
                    if (!proc.HasExited)
                    {
                        proc.Kill(entireProcessTree: true);
                        proc.WaitForExit(3000);
                    }
                }
                catch { }
                finally { proc.Dispose(); }
            }
        }
        catch { }
    }

    public static async Task InstallAsync(
        InstallOptions opts,
        IProgress<(int Percent, string Status)>? progress,
        CancellationToken ct)
    {
        string targetDir = Path.GetFullPath(opts.InstallDir.Trim());
        if (string.IsNullOrWhiteSpace(targetDir))
        {
            throw new ArgumentException("Install directory cannot be empty.");
        }

        progress?.Report((5, "Stopping any running mnemonic instance..."));
        StopRunningMnemonic();
        await Task.Delay(250, ct).ConfigureAwait(false);

        Directory.CreateDirectory(targetDir);

        var asm = Assembly.GetExecutingAssembly();
        await using Stream? resStream = asm.GetManifestResourceStream(PayloadResourceName);
        if (resStream == null)
        {
            throw new InvalidOperationException("Embedded payload missing in installer binary.");
        }

        progress?.Report((10, "Extracting mnemonic v5.6.0 & Direct I/O engine..."));
        using (var archive = new ZipArchive(resStream, ZipArchiveMode.Read, leaveOpen: false))
        {
            var fileEntries = archive.Entries.Where(e => !string.IsNullOrEmpty(e.Name)).ToList();
            int total = Math.Max(1, fileEntries.Count);

            // Detect common single top-level prefix (e.g. "mnemonic-win64/") so files unpack directly into targetDir
            string? stripPrefix = null;
            if (fileEntries.Count > 0)
            {
                string first = fileEntries[0].FullName.Replace('\\', '/');
                int slash = first.IndexOf('/');
                if (slash > 0)
                {
                    string cand = first[..(slash + 1)];
                    if (fileEntries.All(e => e.FullName.Replace('\\', '/').StartsWith(cand, StringComparison.OrdinalIgnoreCase)))
                    {
                        stripPrefix = cand;
                    }
                }
            }

            int done = 0;
            foreach (var entry in fileEntries)
            {
                ct.ThrowIfCancellationRequested();
                string rel = entry.FullName.Replace('\\', '/');
                if (stripPrefix != null && rel.StartsWith(stripPrefix, StringComparison.OrdinalIgnoreCase))
                {
                    rel = rel[stripPrefix.Length..];
                }
                if (string.IsNullOrWhiteSpace(rel)) continue;

                string targetPrefix = targetDir.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
                string destPath = Path.GetFullPath(Path.Combine(targetDir, rel.Replace('/', Path.DirectorySeparatorChar)));
                if (!destPath.StartsWith(targetPrefix, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException($"Unsafe archive path: {entry.FullName}");
                }

                Directory.CreateDirectory(Path.GetDirectoryName(destPath)!);
                await using (var src = entry.Open())
                await using (var dst = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None, 131072, useAsync: true))
                {
                    await src.CopyToAsync(dst, ct).ConfigureAwait(false);
                }

                done++;
                int pct = 10 + (int)(75.0 * done / total);
                progress?.Report((pct, $"Installed {Path.GetFileName(destPath)} ({done}/{total})"));
            }
        }

        string exePath = Path.Combine(targetDir, "mnemonic.exe");
        if (!File.Exists(exePath))
        {
            throw new FileNotFoundException("mnemonic.exe not found after extraction.", exePath);
        }

        progress?.Report((88, "Creating uninstaller & Windows app registration..."));
        string uninstallScript = WriteUninstallerScript(targetDir);
        RegisterUninstaller(targetDir, exePath, uninstallScript);

        progress?.Report((94, "Creating shortcuts..."));
        if (opts.CreateDesktopShortcut)
        {
            string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            if (!string.IsNullOrWhiteSpace(desktop))
            {
                CreateWindowsShortcut(
                    Path.Combine(desktop, "mnemonic.lnk"),
                    exePath, "--show", targetDir,
                    "mnemonic — Pure-CPU + NVMe MoE Inference");
            }
        }

        if (opts.CreateStartMenuShortcut)
        {
            string startDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.Programs),
                "mnemonic");
            Directory.CreateDirectory(startDir);
            CreateWindowsShortcut(
                Path.Combine(startDir, "mnemonic.lnk"),
                exePath, "--show", targetDir,
                "mnemonic — Pure-CPU + NVMe MoE Inference");
            CreateWindowsShortcut(
                Path.Combine(startDir, "Uninstall mnemonic.lnk"),
                "cmd.exe", $"/c \"{uninstallScript}\"", targetDir,
                "Uninstall mnemonic");
        }

        progress?.Report((100, "Installation complete!"));
    }

    public static string WriteUninstallerScript(string installDir)
    {
        string path = Path.Combine(installDir, "uninstall.cmd");
        string desktopLnk = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "mnemonic.lnk");
        string startDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "mnemonic");
        string cleanDir = installDir.TrimEnd('\\');

        var lines = new[]
        {
            "@echo off",
            "setlocal",
            "echo Uninstalling mnemonic...",
            "taskkill /F /IM mnemonic.exe >nul 2>&1",
            "taskkill /F /IM llama-server-noomp.exe >nul 2>&1",
            "taskkill /F /IM llama-server-clang.exe >nul 2>&1",
            "ping -n 2 127.0.0.1 >nul",
            $"if exist \"{desktopLnk}\" del /f /q \"{desktopLnk}\" >nul 2>&1",
            $"if exist \"{startDir}\" rmdir /s /q \"{startDir}\" >nul 2>&1",
            $"reg delete \"HKCU\\{UninstallRegKey}\" /f >nul 2>&1",
            "echo mnemonic has been removed. Models folder was preserved.",
            $"start \"\" /b cmd /c \"ping -n 3 127.0.0.1 >nul & rmdir /s /q \"{cleanDir}\"\"",
        };

        // Windows cmd.exe requires CRLF line endings for reliable batch parsing!
        string script = string.Join("\r\n", lines) + "\r\n";
        File.WriteAllText(path, script, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        return path;
    }

    public static void RegisterUninstaller(string installDir, string exePath, string uninstallScript)
    {
        long totalBytes = 0;
        try
        {
            foreach (var f in Directory.EnumerateFiles(installDir, "*", SearchOption.AllDirectories))
            {
                totalBytes += new FileInfo(f).Length;
            }
        }
        catch { }

        using var key = Registry.CurrentUser.CreateSubKey(UninstallRegKey);
        key.SetValue("DisplayName", "mnemonic");
        key.SetValue("DisplayVersion", AppVersion);
        key.SetValue("Publisher", "TheRofli");
        key.SetValue("InstallLocation", installDir);
        key.SetValue("DisplayIcon", exePath);
        key.SetValue("UninstallString", $"cmd.exe /c \"{uninstallScript}\"");
        key.SetValue("URLInfoAbout", "https://github.com/TheRofli/mnemonic");
        key.SetValue("EstimatedSize", (int)(totalBytes / 1024), RegistryValueKind.DWord);
        key.SetValue("NoModify", 1, RegistryValueKind.DWord);
        key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
    }

    public static void CreateWindowsShortcut(string lnkPath, string targetPath, string arguments, string workingDir, string description)
    {
        // Standard COM IShellLinkW — zero external WScript / PowerShell dependencies!
        var link = (IShellLinkW)new ShellLinkCoClass();
        try
        {
            link.SetPath(targetPath);
            link.SetArguments(arguments);
            link.SetWorkingDirectory(workingDir);
            link.SetDescription(description);
            if (targetPath.EndsWith(".exe", StringComparison.OrdinalIgnoreCase))
            {
                link.SetIconLocation(targetPath, 0);
            }
            var file = (IPersistFile)link;
            file.Save(lnkPath, false);
        }
        finally
        {
            Marshal.FinalReleaseComObject(link);
        }
    }

    [ComImport]
    [Guid("00021401-0000-0000-C000-000000000046")]
    private class ShellLinkCoClass { }

    [ComImport]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    [Guid("000214F9-0000-0000-C000-000000000046")]
    private interface IShellLinkW
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszFile, int cchMaxPath, IntPtr pfd, int fFlags);
        void GetIDList(out IntPtr ppidl);
        void SetIDList(IntPtr pidl);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszName, int cchMaxName);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string pszName);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszDir, int cchMaxPath);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string pszDir);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszArgs, int cchMaxPath);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string pszArgs);
        void GetHotkey(out short pwHotkey);
        void SetHotkey(short wHotkey);
        void GetShowCmd(out int piShowCmd);
        void SetShowCmd(int iShowCmd);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszIconPath, int cchIconPath, out int piIcon);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string pszIconPath, int iIcon);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string pszPathRel, int dwReserved);
        void Resolve(IntPtr hwnd, int fFlags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string pszFile);
    }

    [ComImport]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    [Guid("0000010b-0000-0000-C000-000000000046")]
    private interface IPersistFile
    {
        void GetClassID(out Guid pClassID);
        void IsDirty();
        void Load([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, uint dwMode);
        void Save([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, [MarshalAs(UnmanagedType.Bool)] bool fRemember);
        void SaveCompleted([MarshalAs(UnmanagedType.LPWStr)] string pszFileName);
        void GetCurFile([MarshalAs(UnmanagedType.LPWStr)] out string ppszFileName);
    }
}
