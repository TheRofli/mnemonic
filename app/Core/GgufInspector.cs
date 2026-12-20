using System.Text;
using System.Text.RegularExpressions;

namespace Mnemonic.App.Core;

public sealed record GgufModelInfo(
    string Path,
    IReadOnlyList<string> SplitFiles,
    string Arch,
    string Name,
    int NLayer,
    int NEmbd,
    int NExperts,
    int KTrain,
    int FfnExpDim,
    int NKvHeads,
    int HeadDim,
    long TotalBytes,
    long RoutedBytes,
    long DenseBytes,
    long LazyBytes,
    long BlkNextnBytes,
    long ActiveBytesPerTok,
    bool HasRouterBias,
    bool HasAttnNorm,
    long KvQ84kBytes,
    int NAttnLayers = 0,
    int MaxContext = 131072,
    int MoeLayers = 0,      // layers that hold routed experts (0 = unknown: treat every layer as MoE)
    long OutputBytes = 0,   // LM head (output.weight), part of DenseBytes; 0 when it is tied to the token embeddings
    int MtpLayers = 0,      // multi-token-prediction blocks in the file ({arch}.nextn_predict_layers): a built-in MTP draft
    int NLoops = 1,         // looped transformer passes ({arch}.num_loops, e.g. Nanbeige4.3-3B = 2 -> 22 physical x 2 = 44 logical)
    double SamplingTemp = 0,   // the model's own recommended sampling (general.sampling.*), 0 = not given
    int SamplingTopK = 0,
    double SamplingTopP = 0,
    // v9.1: the MTP block ships as a separate "shared" sidecar (Qwen3.8-Flash-Next MTP/mtp-...-shared-*.gguf: blk.N only, it
    // borrows the model's token embeddings and LM head); NLayer / MtpLayers / byte counts above already include it, and the
    // engine appends it as an extra shard (--shard) with the block count overridden
    string? MtpShardPath = null,
    // v9.3.5: the trunk blocks that hold routed experts (sorted; null = unknown) and the expert tensors of such a block
    // (gate / up / down = 3; NemoChonk's latent experts have up and down only)
    IReadOnlyList<int>? MoeLayerIds = null,
    int ExpertTensorsPerLayer = 3
)
{
    /// <summary>
    /// v9.3.5: blocks without experts sit between expert blocks (NemoChonk: 28 expert blocks among 40, every fifth an
    /// attention block, three dense blocks first). Patterns over the last N blocks then miss expert layers, so the expert
    /// patterns of such models name the expert blocks themselves. A dense prefix alone (mneme-1: block 0) keeps the old ones.
    /// </summary>
    public bool MoeInterleaved
    {
        get
        {
            if (MoeLayerIds is not { Count: > 1 }) return false;
            int trunk = NLayer - MtpLayers;
            var ids = MoeLayerIds.Where(i => i < trunk).ToList();
            return ids.Count > 1 && ids[^1] - ids[0] + 1 > ids.Count;
        }
    }

    /// <summary>v9.3.5: the trunk's expert blocks in order (every trunk block when they are not known).</summary>
    public IReadOnlyList<int> TrunkMoeIds
    {
        get
        {
            int trunk = Math.Max(0, NLayer - MtpLayers);
            return MoeLayerIds is { Count: > 0 } ? MoeLayerIds.Where(i => i < trunk).ToList() : Enumerable.Range(0, trunk).ToList();
        }
    }

    public double RoutedPct => 100.0 * RoutedBytes / Math.Max(1L, RoutedBytes + DenseBytes);
    public bool IsMoe => NExperts > 0 && RoutedBytes > 0;
    public bool IsNarrowExperts => FfnExpDim > 0 && FfnExpDim <= 512;
    public bool SupportsBalanced => (IsMoe && KTrain >= 6) || Arch == "nanbeige";
    public int EffectiveAttnLayers => NAttnLayers > 0 ? NAttnLayers : Math.Max(1, NLayer);
    // v9.3.4: mnemo-kv only where it was validated. On NemoChonk (SSM layers and attention with an indexer, one KV head of
    // 256) it aborted at its first graph (ggml.c:1923, a view past its source)
    public static readonly HashSet<string> MnemoKvArchs = new(StringComparer.OrdinalIgnoreCase)
        { "minicpm5_moe", "qwen4exp", "qwen3next", "nanbeige", "flint", "lfm2moe", "llama", "qwen2", "qwen3", "qwen3moe" };
    public bool SupportsMnemoKv => EffectiveAttnLayers >= 6 && MnemoKvArchs.Contains(Arch ?? "");

    public long ComputeKvBytes(int ctxSize, bool useMnemoKv, double mnemoKvRamFrac, int maxRamPages = 256)
    {
        int nAttn = EffectiveAttnLayers;
        int nKv = Math.Max(1, NKvHeads);
        int hDim = Math.Max(64, HeadDim);
        int ctx = Math.Max(512, ctxSize);
        // Exact FP16 KV bytes = 2 (K+V) * n_attn_layers * n_kv_heads * head_dim * ctx * 2 bytes
        double fp16Bytes = 2.0 * nAttn * nKv * hDim * ctx * 2.0;
        if (useMnemoKv && SupportsMnemoKv)
        {
            double frac = Math.Clamp(mnemoKvRamFrac, 0.10, 1.0);
            int totalPages = (ctx + 31) / 32;
            int ramPages = totalPages;
            if (frac < 0.999)
            {
                int desired = (int)Math.Round(totalPages * frac);
                if (maxRamPages > 0) desired = Math.Min(desired, maxRamPages);
                ramPages = Math.Clamp(desired, 8, totalPages);
            }
            // K8V4 4 KiB-aligned page chunks + 2-level Hierarchical Quest min/max index
            int kVecB = (hDim / 32) * 34;
            int vVecB = (hDim / 32) * 18;
            int rawChunk = nKv * 32 * (kVecB + vVecB);
            int diskChunk = ((rawChunk + 4095) / 4096) * 4096;
            double pagePoolBytes = (double)nAttn * ramPages * diskChunk;
            double questIndexBytes = (double)nAttn * totalPages * (2.0 * nKv * kVecB) * 1.15;
            double mnemoBytes = pagePoolBytes + questIndexBytes + 16.0 * 1024 * 1024;
            return (long)Math.Max(24.0 * 1024 * 1024, mnemoBytes);
        }
        // Stock -ctk q8_0 -ctv q8_0 (~0.54x FP16)
        double q8Bytes = fp16Bytes * 0.54;
        return (long)Math.Max(64.0 * 1024 * 1024, q8Bytes);
    }
}

public static class GgufInspector
{
    private static readonly Regex ReSplit = new(@"^(.*)-(\d{5})-of-(\d{5})\.gguf$", RegexOptions.IgnoreCase | RegexOptions.Compiled);
    private static readonly Regex ReBlk = new(@"^blk\.(\d+)\.", RegexOptions.Compiled);

    private static readonly Dictionary<uint, int> GgufScalarSizes = new()
    {
        [0] = 1, [1] = 1, [2] = 2, [3] = 2, [4] = 4, [5] = 4, [6] = 4, [7] = 1,
        [10] = 8, [11] = 8, [12] = 8,
    };

    // ggml_type -> (block_size, type_size_bytes)
    private static readonly Dictionary<uint, (int BlockSize, int TypeBytes)> GgmlTypeInfo = new()
    {
        [0] = (1, 4),      // F32
        [1] = (1, 2),      // F16
        [2] = (32, 18),    // Q4_0
        [3] = (32, 20),    // Q4_1
        [6] = (32, 22),    // Q5_0
        [7] = (32, 24),    // Q5_1
        [8] = (32, 34),    // Q8_0
        [9] = (32, 36),    // Q8_1
        [10] = (256, 84),  // Q2_K
        [11] = (256, 110), // Q3_K
        [12] = (256, 144), // Q4_K
        [13] = (256, 176), // Q5_K
        [14] = (256, 210), // Q6_K
        [15] = (256, 292), // Q8_K
        [16] = (256, 66),  // IQ2_XXS
        [17] = (256, 74),  // IQ2_XS
        [18] = (256, 98),  // IQ3_XXS
        [19] = (256, 56),  // IQ1_S
        [20] = (32, 18),   // IQ4_NL
        [21] = (256, 110), // IQ3_S
        [22] = (256, 82),  // IQ2_S
        [23] = (256, 136), // IQ4_XS
        [24] = (1, 1),     // I8
        [25] = (1, 2),     // I16
        [26] = (1, 4),     // I32
        [27] = (1, 8),     // I64
        [28] = (1, 8),     // F64
        [29] = (256, 56),  // IQ1_M
        [30] = (1, 2),     // BF16
        [34] = (256, 54),  // TQ1_0
        [35] = (256, 66),  // TQ2_0
        [39] = (32, 17),   // MXFP4
        // v9.1: newer types (Unsloth UD-Q2_K_XL of Qwen3.8 has Q2_0 down_exps); unknown types made the routed size of that
        // file 64.4 GiB instead of 42.9
        [40] = (64, 36),   // NVFP4
        [41] = (128, 18),  // Q1_0
        [42] = (64, 18),   // Q2_0
        [43] = (1, 1),     // F8_E4M3
    };

    /// <summary>The model, with its MTP sidecar when one sits beside it (see <see cref="WithMtpSidecar"/>).</summary>
    public static GgufModelInfo Inspect(string modelPath, IEnumerable<string>? extraSplitDirs = null) =>
        WithMtpSidecar(InspectFiles(modelPath, extraSplitDirs));

    /// <summary>
    /// v9.1: a qwen4exp MoE without its own MTP block runs with the "shared" MTP sidecar found beside it (its folder, the parent
    /// folder that holds one folder per quant, or an MTP/ subfolder of either): blk.N, the next block after the trunk, appended
    /// to the model so the MTP block drafts against the model itself (Qwen3.8-Flash-Next Q2 expert cache: see UPDATES.md).
    /// The sidecar must match the model: same architecture, width and experts, one MTP block, block count one above the trunk's.
    /// </summary>
    public static GgufModelInfo WithMtpSidecar(GgufModelInfo info)
    {
        if (info.MtpLayers > 0 || info.MtpShardPath != null || info.Arch != "qwen4exp" || !info.IsMoe) return info;
        string? side = FindMtpSidecar(info.Path);
        if (side == null) return info;
        try
        {
            var s = InspectFiles(side, null);
            if (s.Arch != info.Arch || s.MtpLayers != 1 || s.NLayer != info.NLayer + 1 || s.NEmbd != info.NEmbd
                || s.NExperts != info.NExperts || s.RoutedBytes <= 0)
            {
                return info;
            }
            // the sidecar's own block count is the trunk's + 1, so its blk.N counts as routed experts and dense weights there
            return info with
            {
                NLayer = s.NLayer,
                MtpLayers = 1,
                TotalBytes = info.TotalBytes + s.TotalBytes,
                RoutedBytes = info.RoutedBytes + s.RoutedBytes,
                DenseBytes = info.DenseBytes + s.DenseBytes,
                MoeLayers = info.MoeLayers > 0 ? info.MoeLayers + Math.Max(1, s.MoeLayers) : 0,
                MtpShardPath = side,
            };
        }
        catch
        {
            return info;
        }
    }

    /// <summary>The "shared" MTP sidecar of a model, if one is beside it: the smallest that matches (Q4_K_M before Q8_0).</summary>
    public static string? FindMtpSidecar(string mainPath)
    {
        try
        {
            string? dir = System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(mainPath));
            if (string.IsNullOrEmpty(dir)) return null;
            string? parent = System.IO.Path.GetDirectoryName(dir);
            var dirs = new List<string> { dir, System.IO.Path.Combine(dir, "MTP") };
            if (!string.IsNullOrEmpty(parent))
            {
                dirs.Add(parent);
                dirs.Add(System.IO.Path.Combine(parent, "MTP"));
            }
            string stem = System.IO.Path.GetFileName(mainPath);
            var mSplit = ReSplit.Match(stem);
            string model = mSplit.Success ? mSplit.Groups[1].Value : System.IO.Path.GetFileNameWithoutExtension(stem);
            // "Qwen3.8-Flash-Next-UD-Q2_K_XL" -> "Qwen3.8-Flash-Next": the sidecar names the model, not the quant
            int ud = model.IndexOf("-UD-", StringComparison.OrdinalIgnoreCase);
            if (ud > 0) model = model[..ud];
            foreach (string d in dirs)
            {
                if (!Directory.Exists(d)) continue;
                var hits = Directory.GetFiles(d, "mtp-*shared*.gguf")
                    .Where(f => System.IO.Path.GetFileName(f).Contains(model, StringComparison.OrdinalIgnoreCase))
                    .OrderBy(f => new FileInfo(f).Length)
                    .ToList();
                if (hits.Count > 0) return hits[0];
            }
        }
        catch { }
        return null;
    }

    private static GgufModelInfo InspectFiles(string modelPath, IEnumerable<string>? extraSplitDirs)
    {
        string fullPath = System.IO.Path.GetFullPath(modelPath);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException($"Model file not found: {fullPath}", fullPath);
        }

        // Discover split parts if named *-00001-of-0000N.gguf (supports Dual-NVMe split folders via extraSplitDirs)
        var splitFiles = new List<string> { fullPath };
        string fileName = System.IO.Path.GetFileName(fullPath);
        string parentDir = System.IO.Path.GetDirectoryName(fullPath) ?? "";
        var mSplit = ReSplit.Match(fileName);
        if (mSplit.Success)
        {
            string prefix = mSplit.Groups[1].Value;
            int totalSplits = int.Parse(mSplit.Groups[3].Value);
            var searchDirs = new List<string>();
            if (!string.IsNullOrWhiteSpace(parentDir)) searchDirs.Add(parentDir);
            string leafDir = string.IsNullOrWhiteSpace(parentDir)
                ? ""
                : System.IO.Path.GetFileName(parentDir.TrimEnd('\\', '/'));
            if (extraSplitDirs != null)
            {
                foreach (string d in extraSplitDirs)
                {
                    if (string.IsNullOrWhiteSpace(d)) continue;
                    try
                    {
                        string fullD = System.IO.Path.GetFullPath(d.Trim());
                        if (Directory.Exists(fullD) && !searchDirs.Contains(fullD, StringComparer.OrdinalIgnoreCase))
                        {
                            searchDirs.Add(fullD);
                        }
                        if (!string.IsNullOrEmpty(leafDir))
                        {
                            string sub = System.IO.Path.Combine(fullD, leafDir);
                            if (Directory.Exists(sub) && !searchDirs.Contains(sub, StringComparer.OrdinalIgnoreCase))
                            {
                                searchDirs.Add(sub);
                            }
                        }
                    }
                    catch { }
                }
            }
            var discovered = new List<string>();
            for (int idx = 1; idx <= totalSplits; idx++)
            {
                string shardName = $"{prefix}-{idx:D5}-of-{totalSplits:D5}.gguf";
                foreach (string dir in searchDirs)
                {
                    string cand = System.IO.Path.Combine(dir, shardName);
                    if (File.Exists(cand))
                    {
                        discovered.Add(cand);
                        break;
                    }
                }
            }
            if (discovered.Count > 0) splitFiles = discovered;
        }

        var kv = new Dictionary<string, object>(StringComparer.Ordinal);
        var tensors = new List<(string Name, ulong[] Dims, uint GType)>();

        for (int si = 0; si < splitFiles.Count; si++)
        {
            using var fs = new FileStream(splitFiles[si], FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 65536);
            using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: false);

            var magic = br.ReadBytes(4);
            if (magic.Length != 4 || magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F')
            {
                throw new InvalidDataException($"Not a valid GGUF file: {splitFiles[si]}");
            }
            uint version = br.ReadUInt32();
            if (version < 2 || version > 10)
            {
                throw new InvalidDataException($"Unsupported GGUF version {version}: {splitFiles[si]}");
            }
            ulong nTensors = br.ReadUInt64();
            ulong nKv = br.ReadUInt64();
            if (nTensors > 500_000 || nKv > 500_000)
            {
                throw new InvalidDataException($"Corrupt GGUF header counts in {splitFiles[si]}");
            }

            for (ulong k = 0; k < nKv; k++)
            {
                string key = ReadGgufString(br);
                uint vtype = br.ReadUInt32();
                bool keep = si == 0
                    && !key.StartsWith("tokenizer.ggml.tokens", StringComparison.Ordinal)
                    && !key.StartsWith("tokenizer.ggml.merges", StringComparison.Ordinal)
                    && !key.StartsWith("tokenizer.ggml.scores", StringComparison.Ordinal)
                    && !key.StartsWith("tokenizer.ggml.token_type", StringComparison.Ordinal);
                object? val = ReadOrSkipValue(br, fs, vtype, keep);
                if (keep && val != null) kv[key] = val;
            }

            for (ulong t = 0; t < nTensors; t++)
            {
                string tname = ReadGgufString(br);
                uint nd = br.ReadUInt32();
                if (nd > 8) throw new InvalidDataException($"Invalid tensor ndims {nd} in {splitFiles[si]}");
                var dims = new ulong[nd];
                for (uint d = 0; d < nd; d++) dims[d] = br.ReadUInt64();
                uint gtype = br.ReadUInt32();
                _ = br.ReadUInt64(); // offset
                tensors.Add((tname, dims, gtype));
            }
        }

        string arch = GetString(kv, "general.architecture", "unknown");
        string name = GetString(kv, "general.name", System.IO.Path.GetFileNameWithoutExtension(fullPath));
        int nLayer = GetInt(kv, $"{arch}.block_count", 0);
        int nLoops = Math.Max(1, GetInt(kv, $"{arch}.num_loops", 1));
        int nEmbd = GetInt(kv, $"{arch}.embedding_length", 0);
        int nExperts = GetInt(kv, $"{arch}.expert_count", 0);
        int kTrain = GetInt(kv, $"{arch}.expert_used_count", 0);
        int ffnExpDim = GetInt(kv, $"{arch}.expert_feed_forward_length", 0);
        var (nKvHeads, nAttnLayers) = GetKvHeadsAndAttnLayers(kv, $"{arch}.attention.head_count_kv", nLayer, 4);
        nAttnLayers *= nLoops;
        int nHead = GetInt(kv, $"{arch}.attention.head_count", 16);
        int headDim = GetInt(kv, $"{arch}.attention.key_length", nHead > 0 && nEmbd > 0 ? Math.Max(64, nEmbd / nHead) : 128);
        int maxCtx = GetInt(kv, $"{arch}.context_length", 131072);

        long totalB = 0, routedB = 0, denseB = 0, lazyB = 0, nextnB = 0, tokEmbdB = 0, outputB = 0;
        bool hasRouterBias = false;
        bool hasAttnNorm = false;
        var moeLayerIds = new HashSet<int>();
        int expertTensors = 0;

        foreach (var (tname, dims, gtype) in tensors)
        {
            long sz = TensorNBytes(dims, gtype);
            totalB += sz;
            if (tname == "token_embd.weight") tokEmbdB += sz;
            if (tname == "output.weight") outputB += sz;

            if (tname.Contains("per_layer_token_embd", StringComparison.Ordinal))
            {
                lazyB += sz;
                continue;
            }
            var mBlk = ReBlk.Match(tname);
            if (mBlk.Success && nLayer > 0 && int.Parse(mBlk.Groups[1].Value) >= nLayer)
            {
                nextnB += sz;
                continue;
            }
            if (tname.Contains("exp_probs_b", StringComparison.Ordinal)) hasRouterBias = true;
            if (tname.EndsWith(".attn_norm.weight", StringComparison.Ordinal)) hasAttnNorm = true;

            if (tname.Contains("_exps.", StringComparison.Ordinal))
            {
                routedB += sz;
                if (tname.EndsWith("_exps.weight", StringComparison.Ordinal)) expertTensors++;
                if (mBlk.Success) moeLayerIds.Add(int.Parse(mBlk.Groups[1].Value));
                if (ffnExpDim == 0 && dims.Length >= 2)
                {
                    ffnExpDim = (int)Math.Min(dims[0], dims[1]);
                }
            }
            else
            {
                denseB += sz;
            }
        }

        long layerDenseB = Math.Max(0L, denseB - tokEmbdB - outputB);
        long activeDenseB = layerDenseB * nLoops + outputB;
        long activeRoutedB = (nExperts > 0 && kTrain > 0) ? (long)(routedB * ((double)kTrain / nExperts)) : 0L;
        long activeB = activeDenseB + activeRoutedB;

        long kvQ84k = (long)(2.0 * Math.Max(1, nAttnLayers) * Math.Max(1, nKvHeads) * Math.Max(64, headDim) * 4096.0 * 2.0 * 0.54);
        kvQ84k = Math.Clamp(kvQ84k, 64L * 1024 * 1024, 768L * 1024 * 1024);

        return new GgufModelInfo(
            Path: fullPath,
            SplitFiles: splitFiles,
            Arch: arch,
            Name: name,
            NLayer: nLayer,
            NEmbd: nEmbd,
            NExperts: nExperts,
            KTrain: kTrain,
            FfnExpDim: ffnExpDim,
            NKvHeads: nKvHeads,
            HeadDim: headDim,
            TotalBytes: totalB,
            RoutedBytes: routedB,
            DenseBytes: denseB,
            LazyBytes: lazyB,
            BlkNextnBytes: nextnB,
            ActiveBytesPerTok: activeB,
            HasRouterBias: hasRouterBias,
            HasAttnNorm: hasAttnNorm,
            KvQ84kBytes: kvQ84k,
            NAttnLayers: nAttnLayers,
            MaxContext: maxCtx,
            MoeLayers: moeLayerIds.Count,
            OutputBytes: outputB,
            MtpLayers: GetInt(kv, $"{arch}.nextn_predict_layers", 0),
            NLoops: nLoops,
            SamplingTemp: GetDouble(kv, "general.sampling.temp", 0),
            SamplingTopK: GetInt(kv, "general.sampling.top_k", 0),
            SamplingTopP: GetDouble(kv, "general.sampling.top_p", 0),
            MoeLayerIds: moeLayerIds.Count > 0 ? moeLayerIds.OrderBy(i => i).ToList() : null,
            ExpertTensorsPerLayer: moeLayerIds.Count > 0 ? Math.Max(1, (int)Math.Round(expertTensors / (double)moeLayerIds.Count)) : 3
        );
    }

    /// <summary>v9.1.1: one tensor's bytes in a GGUF file (absolute offset), for the second-drive accelerator.</summary>
    public sealed record TensorRange(string File, string Name, long Offset, long Bytes, ulong[] Dims);

    /// <summary>v9.1.1: where every tensor's data lies in the given GGUF files (data start aligned to general.alignment).</summary>
    public static List<TensorRange> ReadTensorRanges(IReadOnlyList<string> files)
    {
        var res = new List<TensorRange>();
        foreach (string f in files)
        {
            using var fs = new FileStream(f, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 65536);
            using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: false);
            var magic = br.ReadBytes(4);
            if (magic.Length != 4 || magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F')
                throw new InvalidDataException($"Not a valid GGUF file: {f}");
            uint version = br.ReadUInt32();
            if (version < 2 || version > 10) throw new InvalidDataException($"Unsupported GGUF version {version}: {f}");
            ulong nTensors = br.ReadUInt64();
            ulong nKv = br.ReadUInt64();
            if (nTensors > 500_000 || nKv > 500_000) throw new InvalidDataException($"Corrupt GGUF header counts in {f}");
            long alignment = 32;
            for (ulong k = 0; k < nKv; k++)
            {
                string key = ReadGgufString(br);
                uint vtype = br.ReadUInt32();
                bool want = key == "general.alignment";
                object? val = ReadOrSkipValue(br, fs, vtype, want);
                if (want && val != null) alignment = Math.Max(1, Convert.ToInt64(val));
            }
            var infos = new List<(string Name, ulong[] Dims, uint GType, ulong Off)>();
            for (ulong t = 0; t < nTensors; t++)
            {
                string tname = ReadGgufString(br);
                uint nd = br.ReadUInt32();
                if (nd > 8) throw new InvalidDataException($"Invalid tensor ndims {nd} in {f}");
                var dims = new ulong[nd];
                for (uint d = 0; d < nd; d++) dims[d] = br.ReadUInt64();
                uint gtype = br.ReadUInt32();
                ulong off = br.ReadUInt64();
                infos.Add((tname, dims, gtype, off));
            }
            long dataStart = (fs.Position + alignment - 1) / alignment * alignment;
            foreach (var (n, dims, gtype, off) in infos)
                res.Add(new TensorRange(f, n, dataStart + (long)off, TensorNBytes(dims, gtype), dims));
        }
        return res;
    }

    private static string ReadGgufString(BinaryReader br)
    {
        ulong len = br.ReadUInt64();
        if (len > 16 * 1024 * 1024) throw new InvalidDataException($"Corrupt GGUF string length {len}");
        if (len == 0) return "";
        return Encoding.UTF8.GetString(br.ReadBytes((int)len));
    }

    private static object? ReadOrSkipValue(BinaryReader br, Stream fs, uint vtype, bool keep)
    {
        if (vtype == 8) // STRING
        {
            ulong len = br.ReadUInt64();
            if (keep && len <= 4096)
            {
                return len == 0 ? "" : Encoding.UTF8.GetString(br.ReadBytes((int)len));
            }
            fs.Seek((long)len, SeekOrigin.Current);
            return null;
        }
        if (vtype == 9) // ARRAY
        {
            uint atype = br.ReadUInt32();
            ulong count = br.ReadUInt64();
            if (GgufScalarSizes.TryGetValue(atype, out int elemSz))
            {
                long totalBytes = (long)count * elemSz;
                if (keep && count <= 64)
                {
                    var list = new List<double>((int)count);
                    for (ulong i = 0; i < count; i++)
                    {
                        var v = ReadScalar(br, atype);
                        list.Add(Convert.ToDouble(v));
                    }
                    return list;
                }
                fs.Seek(totalBytes, SeekOrigin.Current);
                return null;
            }
            for (ulong i = 0; i < count; i++) ReadOrSkipValue(br, fs, atype, keep: false);
            return null;
        }
        if (!GgufScalarSizes.TryGetValue(vtype, out int sz))
        {
            throw new InvalidDataException($"Unknown GGUF metadata type {vtype}");
        }
        if (!keep)
        {
            fs.Seek(sz, SeekOrigin.Current);
            return null;
        }
        return ReadScalar(br, vtype);
    }

    private static object ReadScalar(BinaryReader br, uint vtype) => vtype switch
    {
        0 => br.ReadByte(),
        1 => br.ReadSByte(),
        2 => br.ReadUInt16(),
        3 => br.ReadInt16(),
        4 => br.ReadUInt32(),
        5 => br.ReadInt32(),
        6 => br.ReadSingle(),
        7 => br.ReadByte() != 0,
        10 => br.ReadUInt64(),
        11 => br.ReadInt64(),
        12 => br.ReadDouble(),
        _ => throw new InvalidDataException($"Unknown scalar GGUF type {vtype}"),
    };

    private static long TensorNBytes(ulong[] dims, uint gtype)
    {
        if (dims.Length == 0) return 0;
        var (blk, bsz) = GgmlTypeInfo.TryGetValue(gtype, out var ti) ? ti : (1, 2);
        long elems = 1;
        foreach (ulong d in dims) elems *= (long)d;
        return blk > 1 ? (elems / blk) * bsz : elems * bsz;
    }

    private static string GetString(Dictionary<string, object> kv, string key, string fallback) =>
        kv.TryGetValue(key, out var v) ? (v.ToString() ?? fallback) : fallback;

    private static double GetDouble(Dictionary<string, object> kv, string key, double fallback)
    {
        if (!kv.TryGetValue(key, out var v)) return fallback;
        try { return Math.Round(Convert.ToDouble(v, System.Globalization.CultureInfo.InvariantCulture), 3); } catch { return fallback; }
    }

    private static int GetInt(Dictionary<string, object> kv, string key, int fallback)
    {
        if (!kv.TryGetValue(key, out var v)) return fallback;
        try { return Convert.ToInt32(v); } catch { return fallback; }
    }

    private static (int KvHeads, int AttnLayers) GetKvHeadsAndAttnLayers(Dictionary<string, object> kv, string key, int nLayer, int fallback)
    {
        int attnLayers = Math.Max(1, nLayer);
        // Check recurrent_layers array (e.g. qwen4exp)
        string recKey = key.Replace("head_count_kv", "recurrent_layers", StringComparison.Ordinal);
        if (kv.TryGetValue(recKey, out var recObj) && recObj is List<double> recArr && recArr.Count > 0)
        {
            int nonRec = recArr.Count(x => x == 0.0);
            if (nonRec > 0) attnLayers = nonRec;
        }
        // Check sliding_window_pattern bool array (e.g. Flint v1.1: 35 SWA true + 14 NoPE full-attn false)
        string swaKey = key.Replace("head_count_kv", "sliding_window_pattern", StringComparison.Ordinal);
        if (kv.TryGetValue(swaKey, out var swaObj) && swaObj is List<double> swaArr && swaArr.Count > 0)
        {
            int nonSwa = swaArr.Count(x => x == 0.0);
            if (nonSwa > 0) attnLayers = nonSwa;
        }
        // v9.1: a scalar head count with a full-attention interval (Qwen3.8-Flash-Next: 48 blocks, every 4th full attention,
        // the rest delta-net): only those blocks keep a KV cache (12, not 48: the KV was planned 4x too large)
        string faiKey = key.Replace("attention.head_count_kv", "full_attention_interval", StringComparison.Ordinal);
        int faInterval = 0;
        if (kv.TryGetValue(faiKey, out var faiObj))
        {
            try { faInterval = Convert.ToInt32(faiObj); } catch { faInterval = 0; }
        }
        if (!kv.TryGetValue(key, out var v)) return (fallback, attnLayers);
        if (v is List<double> arr)
        {
            var nz = arr.Where(x => x > 0).ToList();
            return nz.Count > 0 ? ((int)Math.Round(nz.Average()), nz.Count) : (fallback, attnLayers);
        }
        if (faInterval > 1 && attnLayers == Math.Max(1, nLayer))
        {
            attnLayers = Math.Max(1, nLayer / faInterval);
        }
        try { return (Convert.ToInt32(v), attnLayers); } catch { return (fallback, attnLayers); }
    }
}
