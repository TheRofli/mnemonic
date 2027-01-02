using System.Buffers;
using System.Diagnostics;

namespace Mnemonic.App.Core;

/// <summary>
/// v9.8.1: some models look a part of every token up in a large table (Qwen4: 16 rows a token out of 160 million, 10.7 GiB). The
/// engine maps that table and reads only the rows it needs, so each new document costs a hundred thousand small reads from the
/// SSD before the GPU can start. Right after a launch the app reads the table once from start to end, a few seconds of large
/// reads, and Windows keeps it in its file cache: memory that counts as free and goes to any program that asks for it.
/// Measured on a Ryzen 7 5800XT with an RTX 4070 SUPER and a 970 EVO Plus, Qwen4, documents of ~6K tokens read for the first
/// time: 1,330 / 1,880 / 1,950 tok/s from the SSD, 2,770 / 3,040 / 3,060 with the table read before.
/// </summary>
public static class TableWarmup
{
    public const double KeepFreeGib = 4.0;      // what stays free of it
    public const long MinBytes = 256L << 20;    // below this the engine loads the table itself, or it is not worth it
    private const int Block = 4 << 20;

    public static bool EnabledByEnvironment =>
        !string.Equals(Environment.GetEnvironmentVariable("MNEMONIC_TABLE_WARMUP"), "0", StringComparison.Ordinal);

    /// <summary>How much of the table is read: all of it when it fits beside <see cref="KeepFreeGib"/>, else the part that does. The rows
    /// are hashed or sorted by how common the token is, so a part from the start is worth at least its share.</summary>
    public static long BytesToRead(long tableBytes, double availGib)
    {
        long room = (long)((availGib - KeepFreeGib) * 1073741824.0);
        long n = Math.Min(tableBytes, room);
        return n < MinBytes ? 0 : n;
    }

    public static async Task<(long Bytes, double Sec)> RunAsync(GgufModelInfo info, CancellationToken ct, double? availGib = null)
    {
        // Gemma 3n's table is a part of the loaded model
        if (!EnabledByEnvironment || info.LazyBytes < MinBytes || info.Arch == "gemma3n") return (0, 0);
        var sw = Stopwatch.StartNew();
        long done = 0;
        byte[] buf = ArrayPool<byte>.Shared.Rent(Block);
        try
        {
            var files = info.SplitFiles.Count > 0 ? info.SplitFiles : new[] { info.Path };
            foreach (var t in GgufInspector.ReadTensorRanges(files).Where(r => r.Name.Contains("per_layer_token_embd", StringComparison.Ordinal)))
            {
                long todo = BytesToRead(t.Bytes, availGib ?? HardwareProbe.ReadMemoryNow().AvailGib);
                if (todo == 0) continue;
                // no SequentialScan: with it Windows drops the pages behind the reader first
                using var h = File.OpenHandle(t.File, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, FileOptions.Asynchronous);
                for (long at = 0; at < todo;)
                {
                    int n = await RandomAccess.ReadAsync(h, buf.AsMemory(0, (int)Math.Min(Block, todo - at)), t.Offset + at, ct).ConfigureAwait(false);
                    if (n <= 0) break;
                    at += n;
                    done += n;
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException) { } // the engine reads the rows itself, as before
        finally
        {
            ArrayPool<byte>.Shared.Return(buf);
        }
        return (done, sw.Elapsed.TotalSeconds);
    }
}
