using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using Microsoft.Win32.SafeHandles;

namespace Mnemonic.App.Core;

/// <summary>
/// v9.2 second-drive accelerator: a sparse partial copy of a model on another NVMe that holds only the experts read from
/// disk most often (by the model's profile, past the ones the RAM pool keeps), within a small budget. The files keep the
/// model's names and sizes; the unwritten parts take no space. The engine lists the allocated ranges of such a copy and
/// reads a slice from it only if the slice lies inside one, from the drive with fewer reads in flight
/// (LLAMA_MOE_SSD_MIRROR_DIR). Each copied range covers whole 64 KiB units (the NTFS sparse allocation unit), so every
/// allocated byte is the model's own, and each is read back and compared before the copy is used.
/// </summary>
public static class SecondDriveAccelerator
{
    public const int Unit = 64 * 1024;

    public sealed record Range(string File, long Begin, long End)
    {
        public long Length => End - Begin;
    }

    public sealed record Plan(IReadOnlyList<Range> Ranges, long Bytes, int Experts, double UseShare);

    private static readonly Regex ReExps = new(@"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$", RegexOptions.Compiled);

    /// <summary>Use counts per (layer, expert) of an MNEME_PROF_V1 / MNEMO_PROF_V1 profile.</summary>
    public static Dictionary<(int Layer, int Expert), long> ReadProfile(string path)
    {
        var use = new Dictionary<(int, int), long>();
        using var r = new StreamReader(path);
        string? head = r.ReadLine();
        if (head == null || !(head.StartsWith("MNEME_PROF_V1") || head.StartsWith("MNEMO_PROF_V1"))) return use;
        string? line;
        while ((line = r.ReadLine()) != null)
        {
            var p = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (p.Length < 4 || p[0] != "L" || !int.TryParse(p[1], out int il)) continue;
            for (int i = 4; i < p.Length; i++)
            {
                int c = p[i].IndexOf(':');
                if (c > 0 && int.TryParse(p[i].AsSpan(0, c), out int e) && long.TryParse(p[i].AsSpan(c + 1), out long n))
                    use[(il, e)] = n;
            }
        }
        return use;
    }

    /// <summary>
    /// The ranges to copy: the experts ranked by uses per byte, the first <paramref name="skipBytes"/> passed over (the RAM
    /// pool serves them), the next up to <paramref name="budgetBytes"/>, widened to whole 64 KiB units and merged per file.
    /// </summary>
    public static Plan MakePlan(IReadOnlyList<string> files, string profilePath, long skipBytes, long budgetBytes)
    {
        var experts = new Dictionary<(int, int), List<Range>>();
        foreach (var t in GgufInspector.ReadTensorRanges(files))
        {
            var m = ReExps.Match(t.Name);
            if (!m.Success || t.Dims.Length < 3) continue;
            int il = int.Parse(m.Groups[1].Value);
            long nExp = (long)t.Dims[^1];
            if (nExp <= 0) continue;
            long stride = t.Bytes / nExp;
            for (int e = 0; e < nExp; e++)
            {
                if (!experts.TryGetValue((il, e), out var l)) experts[(il, e)] = l = new List<Range>();
                l.Add(new Range(t.File, t.Offset + e * stride, t.Offset + (e + 1) * stride));
            }
        }
        var use = ReadProfile(profilePath);
        long Bytes((int, int) k) => experts[k].Sum(r => r.Length);
        var order = experts.Keys.OrderByDescending(k => (use.TryGetValue(k, out long u) ? u : 0) / (double)Math.Max(1, Bytes(k))).ToList();
        long acc = 0, taken = 0, usedTaken = 0, usedAll = Math.Max(1, use.Values.Sum());
        var picked = new List<(int, int)>();
        foreach (var k in order)
        {
            long b = Bytes(k);
            if (acc < skipBytes) { acc += b; continue; }
            if (taken + b > budgetBytes) break;
            picked.Add(k);
            taken += b;
            usedTaken += use.TryGetValue(k, out long u) ? u : 0;
        }
        var ranges = new List<Range>();
        foreach (var g in picked.SelectMany(k => experts[k]).GroupBy(r => r.File, StringComparer.OrdinalIgnoreCase))
        {
            long size = new FileInfo(g.Key).Length;
            var sorted = g.Select(r => (B: r.Begin / Unit * Unit, E: Math.Min(size, (r.End + Unit - 1) / Unit * Unit))).OrderBy(x => x.B).ToList();
            long cb = -1, ce = -1;
            foreach (var (b, e) in sorted)
            {
                if (cb >= 0 && b <= ce) { ce = Math.Max(ce, e); continue; }
                if (cb >= 0) ranges.Add(new Range(g.Key, cb, ce));
                cb = b; ce = e;
            }
            if (cb >= 0) ranges.Add(new Range(g.Key, cb, ce));
        }
        return new Plan(ranges, ranges.Sum(r => r.Length), picked.Count, usedTaken / (double)usedAll);
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool DeviceIoControl(SafeFileHandle h, uint code, IntPtr inBuf, uint inSize, IntPtr outBuf, uint outSize,
        out uint returned, IntPtr overlapped);

    private const uint FsctlSetSparse = 0x000900C4;

    /// <summary>
    /// Writes the plan's ranges into sparse files of the same names and sizes in <paramref name="dstDir"/>, reads each back
    /// and compares it with the model; a mismatch deletes the copy. Returns the bytes copied.
    /// </summary>
    public static async Task<long> BuildAsync(Plan plan, string dstDir, IProgress<double>? progress, CancellationToken ct)
    {
        Directory.CreateDirectory(dstDir);
        long done = 0, total = Math.Max(1, plan.Bytes);
        var buf = new byte[4 << 20];
        var chk = new byte[4 << 20];
        foreach (var g in plan.Ranges.GroupBy(r => r.File, StringComparer.OrdinalIgnoreCase))
        {
            string dst = Path.Combine(dstDir, Path.GetFileName(g.Key));
            string tmp = dst + ".partial";   // the model's name only once the copy is verified
            long size = new FileInfo(g.Key).Length;
            if (File.Exists(tmp)) File.Delete(tmp);
            try
            {
                using (var src = new FileStream(g.Key, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1 << 16, FileOptions.Asynchronous))
                using (var outp = new FileStream(tmp, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Read, 1 << 16, FileOptions.Asynchronous))
                {
                    if (!DeviceIoControl(outp.SafeFileHandle, FsctlSetSparse, IntPtr.Zero, 0, IntPtr.Zero, 0, out _, IntPtr.Zero))
                        throw new IOException($"cannot make {tmp} sparse (error {Marshal.GetLastWin32Error()})");
                    outp.SetLength(size);
                    foreach (var r in g)
                    {
                        for (long c = r.Begin; c < r.End; c += buf.Length)
                        {
                            ct.ThrowIfCancellationRequested();
                            int n = (int)Math.Min(buf.Length, r.End - c);
                            src.Position = c;
                            await ReadExactlyAsync(src, buf, n, ct);
                            outp.Position = c;
                            await outp.WriteAsync(buf.AsMemory(0, n), ct);
                            done += n;
                            progress?.Report(0.9 * done / total);
                        }
                    }
                    await outp.FlushAsync(ct);
                    outp.Flush(flushToDisk: true);   // on the disk before it is read back and named as the model
                }
                // read back and compare every range
                using (var src = new FileStream(g.Key, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1 << 16, FileOptions.Asynchronous))
                using (var back = new FileStream(tmp, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.Asynchronous))
                {
                    foreach (var r in g)
                    {
                        using var ha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                        using var hb = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                        for (long c = r.Begin; c < r.End; c += buf.Length)
                        {
                            ct.ThrowIfCancellationRequested();
                            int n = (int)Math.Min(buf.Length, r.End - c);
                            src.Position = c; back.Position = c;
                            await ReadExactlyAsync(src, buf, n, ct);
                            await ReadExactlyAsync(back, chk, n, ct);
                            ha.AppendData(buf, 0, n);
                            hb.AppendData(chk, 0, n);
                        }
                        if (!ha.GetHashAndReset().AsSpan().SequenceEqual(hb.GetHashAndReset()))
                            throw new IOException($"the copy of {Path.GetFileName(g.Key)} differs from the model at {r.Begin}");
                    }
                }
                File.Move(tmp, dst, overwrite: true);
            }
            catch
            {
                try { File.Delete(tmp); } catch { }
                throw;
            }
        }
        progress?.Report(1.0);
        return done;
    }

    private static async Task ReadExactlyAsync(Stream s, byte[] buf, int n, CancellationToken ct)
    {
        int got = 0;
        while (got < n)
        {
            int k = await s.ReadAsync(buf.AsMemory(got, n - got), ct);
            if (k <= 0) throw new EndOfStreamException();
            got += k;
        }
    }

    /// <summary>The allocated bytes of the model files in a directory (a sparse copy's real size on disk).</summary>
    public static long AllocatedBytes(string dir)
    {
        long sum = 0;
        if (!Directory.Exists(dir)) return 0;
        foreach (var f in Directory.EnumerateFiles(dir, "*.gguf"))
        {
            uint lo = GetCompressedFileSizeW(f, out uint hi);
            if (lo == 0xFFFFFFFF && Marshal.GetLastWin32Error() != 0) continue;
            sum += ((long)hi << 32) | lo;
        }
        return sum;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern uint GetCompressedFileSizeW(string lpFileName, out uint lpFileSizeHigh);
}
