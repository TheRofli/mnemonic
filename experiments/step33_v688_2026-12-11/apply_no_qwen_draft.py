"""v6.8.9: Qwen4's download no longer fetches the separate MTP draft (2.0 GB Q8_0): the model file carries its MTP block
(blk.40 + nextn tensors, qwen4exp.nextn_predict_layers = 1, checked in qwen4_e5-00001-of-00002.gguf), which the app uses
since v6.8.8. The E5 step that compressed the draft goes too; the preview plan knows the model drafts with its own block."""
from pathlib import Path
A = Path(r"D:\Research\moe-ssd-cpu\app")

def patch(rel, edits):
    p = A / rel
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8")
    crlf = "\r\n" in t
    t = t.replace("\r\n", "\n")
    for old, new in edits:
        n = t.count(old)
        assert n == 1, f"{rel}: {n}x {old[:80]!r}"
        t = t.replace(old, new)
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))
    print("patched", rel, len(edits))

patch("Core/ModelCatalog.cs", [
    ("            DownloadGib: 34.64,\n            FinalDiskGib: 33.1,\n            PeakDiskGib: 56.5,\n            SupportsE5: true,\n"
     "            E5Description: \"E5 V2a (-617 MiB, PPL -0.89%) + MTP Q4_0 (1.00 GiB)\",\n",
     "            DownloadGib: 32.77,\n            FinalDiskGib: 32.2,\n            PeakDiskGib: 53.6,\n            SupportsE5: true,\n"
     "            E5Description: \"E5 V2a (-617 MiB, PPL -0.89%); drafts with its own MTP block\",\n"),
    ("                new CatalogModelFile(\n"
     "                    Role: \"draft\",\n"
     "                    FileName: \"mtp-Qwen4-35B-A3B-Q8_0.gguf\",\n"
     "                    Url: \"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf\",\n"
     "                    ExpectedBytes: 2_007_000_000L\n"
     "                ),\n",
     "                // no separate MTP draft: the model file carries its MTP block (blk.40, nextn_predict_layers = 1),\n"
     "                // which drafts against the model itself (v6.8.8); the 2.0 GB mtp-Qwen4 sidecar is never loaded\n"),
    ("                    NAttnLayers: 10,\n                    MaxContext: 1048576),\n"
     "                assumeE5 ? \"mtp-Qwen4-35B-A3B-Q4_0-65k.gguf\" : \"mtp-Qwen4-35B-A3B-Q8_0.gguf\"\n",
     "                    NAttnLayers: 10,\n                    MaxContext: 1048576,\n                    MtpLayers: 1),\n"
     "                null   // drafts with its own MTP block\n"),
])

patch("Core/ModelDownloader.cs", [
    ("            // 1. Compress MTP Q8_0 -> Q4_0\n"
     "            string mtpSrc = Path.Combine(modelDir, \"mtp-Qwen4-35B-A3B-Q8_0.gguf\");\n"
     "            string mtpTmp = Path.Combine(modelDir, \"mtp-Qwen4-35B-A3B-Q4_0.e5tmp.gguf\");\n"
     "            string mtpDst = Path.Combine(modelDir, \"mtp-Qwen4-35B-A3B-Q4_0.gguf\");\n"
     "            if (File.Exists(mtpSrc) && !File.Exists(mtpDst))\n"
     "            {\n"
     "                progress.Report(new DownloadProgress(spec.Id, 3, 3, \"MTP Q4_0\", 0, 1, 0, \"optimizing_e5\", \"Compressing Qwen4 MTP sidecar Q8_0 -> Q4_0...\"));\n"
     "                var mArgs = new[] { \"--allow-requantize\", mtpSrc, mtpTmp, \"Q4_0\", qThreads.ToString() };\n"
     "                await RunValidatedQuantizeSwapAsync(quantizeExePath, mArgs, env, mtpSrc, mtpTmp, mtpDst, ct).ConfigureAwait(false);\n"
     "            }\n\n"
     "            // 2. Optimize split-1 via E5 V2a",
     "            // (no MTP sidecar to compress since v6.8.9: the model drafts with its own MTP block)\n"
     "            // Optimize split-1 via E5 V2a"),
])

patch("Tests/ModelPlanningTests.cs", [
    ("        Assert.Contains(list, m => m.Id == \"qwen4\" && m.Files.Count == 3 && m.Files[0].Url.Contains(\"unsloth/Qwen4-35B-A3B-GGUF\"));\n",
     "        // Qwen4: the two model splits only; its MTP block is inside the model file (no separate draft download)\n"
     "        Assert.Contains(list, m => m.Id == \"qwen4\" && m.Files.Count == 2 && m.Files[0].Url.Contains(\"unsloth/Qwen4-35B-A3B-GGUF\")\n"
     "            && m.Files.All(f => f.Role != \"draft\"));\n"),
])
