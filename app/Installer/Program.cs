namespace Mnemonic.Installer;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        // Support automated silent install for CI / testing: mnemonic-setup.exe --silent "<targetDir>"
        if (args.Length >= 2 && args[0].Equals("--silent", StringComparison.OrdinalIgnoreCase))
        {
            var opts = new InstallOptions(
                InstallDir: args[1],
                CreateDesktopShortcut: false,
                CreateStartMenuShortcut: false,
                LaunchAfterInstall: false);
            InstallerEngine.InstallAsync(opts, null, CancellationToken.None).GetAwaiter().GetResult();
            return;
        }

        ApplicationConfiguration.Initialize();
        Application.Run(new SetupForm());
    }
}
