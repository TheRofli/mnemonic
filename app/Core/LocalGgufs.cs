using System.Diagnostics;
using System.Text.RegularExpressions;

namespace Mnemonic.App.Core;

/// <summary>
/// v9.5.5: the GGUF models in the models folder that nobody added by hand. Control used to list only the curated models, the
/// Hub's downloads and files picked with "+ Local GGUF": a file copied or downloaded into the folder any other way stayed
/// invisible.
/// </summary>
public static partial class LocalGgufs
{
    private const long MinBytes = 50L << 20;
    private const int MaxDepth = 5;
    private const int MaxFound = 64;
    private static readonly TimeSpan Budget = TimeSpan.FromSeconds(2);   // a models folder set to a whole drive must not hold the app

    [GeneratedRegex(@"-(\d{5})-of-(\d{5})$", RegexOptions.CultureInvariant)]
    private static partial Regex SplitName();

    /// <summary>
    /// Runnable GGUFs under the folder, by name: whole files, or the first part of a split whose parts are all there. The
    /// curated models' own folders are the catalog's; sidecars (vision projectors, MTP heads, drafts, importance matrices) and
    /// folders starting with "_" or "." (caches) are left out.
    /// </summary>
    public static List<string> Find(string? modelsDir, IEnumerable<string> catalogIds)
    {
        var found = new List<string>();
        if (string.IsNullOrWhiteSpace(modelsDir) || !Directory.Exists(modelsDir)) return found;
        var own = new HashSet<string>(catalogIds, StringComparer.OrdinalIgnoreCase);
        var sw = Stopwatch.StartNew();
        var dirs = new Queue<(string Path, int Depth)>();
        dirs.Enqueue((Path.GetFullPath(modelsDir), 0));
        while (dirs.Count > 0 && found.Count < MaxFound && sw.Elapsed < Budget)
        {
            var (dir, depth) = dirs.Dequeue();
            try
            {
                foreach (string f in Directory.EnumerateFiles(dir, "*.gguf"))
                {
                    if (IsModel(f)) found.Add(f);
                }
                if (depth >= MaxDepth) continue;
                foreach (string d in Directory.EnumerateDirectories(dir))
                {
                    string name = Path.GetFileName(d);
                    if (name.StartsWith('_') || name.StartsWith('.') || name.StartsWith('$')) continue;
                    if (depth == 0 && own.Contains(name)) continue;
                    if ((File.GetAttributes(d) & FileAttributes.ReparsePoint) != 0) continue;
                    dirs.Enqueue((d, depth + 1));
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        }
        found.Sort((a, b) => StringComparer.OrdinalIgnoreCase.Compare(Path.GetFileName(a), Path.GetFileName(b)));
        return found;
    }

    private static bool IsModel(string path)
    {
        // "*.gguf" also matches longer extensions on some volumes
        if (!path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)) return false;
        string name = Path.GetFileNameWithoutExtension(path);
        if (name.StartsWith("mtp-", StringComparison.OrdinalIgnoreCase)) return false;
        foreach (string s in new[] { "mmproj", "imatrix", "dflash", "dspark" })
        {
            if (name.Contains(s, StringComparison.OrdinalIgnoreCase)) return false;
        }
        var parts = Parts(path);
        return parts.Count > 0 && parts.Sum(p => new FileInfo(p).Length) >= MinBytes && HasMagic(path);
    }

    [GeneratedRegex(@"[-_.](?:UD-)?(?:I?Q\d\w*|BF16|F16|F32|MXFP\w*)$", RegexOptions.CultureInvariant | RegexOptions.IgnoreCase)]
    private static partial Regex QuantSuffix();

    /// <summary>
    /// v9.6: the small model that drafts for this one, lying beside it: a DFlash drafter ("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" next
    /// to "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf") of a model without experts, or Gemma 4's assistant ("mtp-gemma-4-12b-it.gguf").
    /// Null: none.
    /// </summary>
    public static string? FindDrafter(string modelPath, string arch, bool isMoe)
    {
        string prefix = arch == "gemma4" ? "mtp-" : "dflash-";
        if (isMoe && arch != "gemma4") return null;
        string? dir = Path.GetDirectoryName(modelPath);
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return null;
        string Base(string name) => QuantSuffix().Replace(name, "");
        string model = Base(DisplayName(modelPath));
        // the drafter of the model itself, or of the one a fine-tune or another quantizer's file started from ("X-GSQ-RCO-IQ3_S.gguf")
        bool Made(string f) => Base(Path.GetFileNameWithoutExtension(f)[prefix.Length..]) is var b && (string.Equals(b, model, StringComparison.OrdinalIgnoreCase)
            || model.StartsWith(b + "-", StringComparison.OrdinalIgnoreCase));
        try
        {
            return Directory.EnumerateFiles(dir, prefix + "*.gguf").Where(f => Made(f) && HasMagic(f))
                .OrderByDescending(f => Base(Path.GetFileNameWithoutExtension(f)).Length).ThenBy(f => new FileInfo(f).Length).FirstOrDefault();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return null; }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> Blocks = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The tokens a DFlash drafter writes in one pass (its block size), 0 when the file does not say.</summary>
    public static int DrafterBlock(string path) => Blocks.GetOrAdd(path, static p =>
    {
        try { return File.Exists(p) ? GgufInspector.ReadInt(p, ".block_size") : 0; }
        catch (Exception) { return 0; }
    });

    /// <summary>Every file of the model (empty: not its first part, or a part is missing).</summary>
    public static IReadOnlyList<string> Parts(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        var m = SplitName().Match(name);
        if (!m.Success) return File.Exists(path) ? new[] { path } : Array.Empty<string>();
        if (m.Groups[1].Value != "00001") return Array.Empty<string>();
        string stem = Path.Combine(Path.GetDirectoryName(path) ?? "", name[..m.Index]);
        var parts = Enumerable.Range(1, int.Parse(m.Groups[2].Value)).Select(i => $"{stem}-{i:D5}-of-{m.Groups[2].Value}.gguf").ToList();
        return parts.All(File.Exists) ? parts : Array.Empty<string>();
    }

    private static bool HasMagic(string path)
    {
        try
        {
            using var s = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 16);
            Span<byte> b = stackalloc byte[4];
            return s.ReadAtLeast(b, 4, false) == 4 && b.SequenceEqual("GGUF"u8);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return false; }
    }

    /// <summary>The name on screen: the file's, without "-00001-of-00002".</summary>
    public static string DisplayName(string path) => SplitName().Replace(Path.GetFileNameWithoutExtension(path), "");

    public static double SizeGib(string path)
    {
        try { return Math.Round(Parts(path).Sum(p => new FileInfo(p).Length) / 1073741824.0, 1); }
        catch (IOException) { return 0.0; }
    }

    /// <summary>The files added by hand first, then the found ones; only what is on disk.</summary>
    public static List<string> Merge(IEnumerable<string> added, IEnumerable<string> found) =>
        added.Concat(found).Where(File.Exists).Distinct(StringComparer.OrdinalIgnoreCase).ToList();

    /// <summary>
    /// What to select when the selected file is gone: the model beside it (another quant of the same repository), a curated
    /// model on this PC, or any other file. Null: the selection stands.
    /// </summary>
    public static string? Replacement(string selected, IReadOnlyList<string> files, IEnumerable<string> installedCatalogIds)
    {
        if (!Path.IsPathRooted(selected) || File.Exists(selected)) return null;
        string? dir = Path.GetDirectoryName(selected);
        return files.FirstOrDefault(f => string.Equals(Path.GetDirectoryName(f), dir, StringComparison.OrdinalIgnoreCase))
            ?? installedCatalogIds.FirstOrDefault() ?? files.FirstOrDefault();
    }
}
