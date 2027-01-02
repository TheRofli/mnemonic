namespace Mnemonic.App.Core;

/// <summary>
/// v9.8.1: a folder of its own for what the NVIDIA driver compiles out of the engine's shaders, for models that find no room in the
/// driver's shared one. The driver keeps the compiled code of every OpenGL and Vulkan program in one cache and stores nothing more when
/// that reaches 1 GB: a model with weight types that compile slowly then compiles them again at every start. Muse Glimmer 30B at
/// IQ3_XXS, each start: loaded in 15.2 s, the first short prompt 22 s, the first chat reply 18 s. With a folder of its own, from the second
/// start on: 6.4 s, 0.3 s and 3.7 s (45 MB on disk). Models whose shaders are in the shared cache keep it: a new folder would compile
/// all of them once more. The driver reads these variables on Windows as it does on Linux; other drivers ignore them.
/// </summary>
public static class DriverShaderCache
{
    public const string PathVar = "__GL_SHADER_DISK_CACHE_PATH", SizeVar = "__GL_SHADER_DISK_CACHE_SIZE", OnVar = "__GL_SHADER_DISK_CACHE";
    public const long FullBytes = 960L << 20, MaxBytes = 2L << 30;
    /// <summary>The short prompt after a load: 0.2-1.5 s with the shaders at hand, 22-47 s where they are compiled.</summary>
    public const double SlowWarmUpSec = 8.0;

    public static bool EnabledByEnvironment =>
        !string.Equals(Environment.GetEnvironmentVariable("MNEMONIC_DRIVER_CACHE"), "0", StringComparison.Ordinal);

    public static string Root => Path.Combine(RunPlanCalculator.ShaderCacheDir, "driver");
    public static string SharedDir => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "NVIDIA", "GLCache");
    private static string ListOf(string root) => Path.Combine(root, "models.txt");

    /// <summary>Points the driver to the folder for a model that is on its list. The driver keeps its files in GLCache\ under it.</summary>
    public static void Apply(IDictionary<string, string?> env, string modelPath, string? root = null, long maxBytes = MaxBytes)
    {
        if (!EnabledByEnvironment || env.ContainsKey(PathVar)) return;    // a path the user set stays
        root ??= Root;
        try
        {
            if (!Listed(root, modelPath)) return;
            string own = Path.Combine(root, "GLCache");
            if (SizeOf(own) > maxBytes / 10 * 9) Directory.Delete(own, true);   // full of old engines' shaders: from the beginning
            env[OnVar] = "1";
            env[PathVar] = root;
            env[SizeVar] = maxBytes.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException) { } // the shared cache, as before
    }

    /// <summary>After a start: a model that compiled while the shared cache is full would compile at every start, so it goes on the list.</summary>
    public static bool NoteWarmUp(string modelPath, double seconds, string? root = null, string? shared = null, long fullBytes = FullBytes)
    {
        if (!EnabledByEnvironment || seconds < SlowWarmUpSec || string.IsNullOrWhiteSpace(modelPath)) return false;
        root ??= Root;
        try
        {
            if (Listed(root, modelPath) || SizeOf(shared ?? SharedDir) < fullBytes) return false;
            Directory.CreateDirectory(root);
            File.AppendAllText(ListOf(root), modelPath.Trim() + "\n");
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException) { return false; }
    }

    private static bool Listed(string root, string modelPath) =>
        File.Exists(ListOf(root)) && File.ReadAllLines(ListOf(root)).Contains(modelPath.Trim(), StringComparer.OrdinalIgnoreCase);

    private static long SizeOf(string dir) =>
        Directory.Exists(dir) ? new DirectoryInfo(dir).EnumerateFiles("*", SearchOption.AllDirectories).Sum(f => f.Length) : 0;
}
