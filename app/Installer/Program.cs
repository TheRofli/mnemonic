namespace Mnemonic.Installer;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        // Automated E2E sandbox test: creates real Desktop & Start Menu .lnk files inside <sandboxDir> without touching real host shortcuts/registry!
        if (args.Length >= 2 && args[0].Equals("--test-sandbox", StringComparison.OrdinalIgnoreCase))
        {
            string sb = Path.GetFullPath(args[1]);
            var opts = new InstallOptions(
                InstallDir: Path.Combine(sb, "app"),
                CreateDesktopShortcut: true,
                CreateStartMenuShortcut: true,
                LaunchAfterInstall: false,
                DesktopDirOverride: Path.Combine(sb, "Desktop"),
                StartMenuDirOverride: Path.Combine(sb, "StartMenu"),
                RegisterInRegistry: false);
            InstallerEngine.InstallAsync(opts, null, CancellationToken.None).GetAwaiter().GetResult();
            return;
        }

        // Standard silent install: mnemonic-setup.exe --silent "<targetDir>"
        if (args.Length >= 2 && args[0].Equals("--silent", StringComparison.OrdinalIgnoreCase))
        {
            var opts = new InstallOptions(
                InstallDir: args[1],
                CreateDesktopShortcut: true,
                CreateStartMenuShortcut: true,
                LaunchAfterInstall: false);
            InstallerEngine.InstallAsync(opts, null, CancellationToken.None).GetAwaiter().GetResult();
            return;
        }

        ApplicationConfiguration.Initialize();
        Application.Run(new SetupForm());
    }
}
