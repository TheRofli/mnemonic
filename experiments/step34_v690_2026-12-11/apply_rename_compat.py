"""After the rename: what must still read the old names. Settings written by v6.8 (MnemeKvEnabled / MnemeKvRamFraction),
prompt caches keyed by the old variable names, and KV slab files left by older engines."""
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

LEGACY = "Mn" + "eme"   # the pre-v6.9 name, spelled so a global rename cannot touch it

patch("Core/AppSettings.cs", [
    ("                var cfg = JsonSerializer.Deserialize<AppSettings>(json, JsonOpts);\n"
     "                if (cfg != null)\n"
     "                {\n",
     "                var cfg = JsonSerializer.Deserialize<AppSettings>(json, JsonOpts);\n"
     "                if (cfg != null)\n"
     "                {\n"
     "                    cfg.MigrateLegacyKeys(json);\n"),
    ("    public void Save(string path)\n",
     "    /// <summary>\n"
     "    /// v6.9 renamed mneme-kv to mnemo-kv. Settings written before keep their KV choices under the old keys: read them when\n"
     "    /// the new ones are absent (the next save writes the new keys only).\n"
     "    /// </summary>\n"
     "    private void MigrateLegacyKeys(string json)\n"
     "    {\n"
     "        try\n"
     "        {\n"
     "            using var doc = JsonDocument.Parse(json);\n"
     "            var props = doc.RootElement.EnumerateObject().ToDictionary(p => p.Name, p => p.Value, StringComparer.OrdinalIgnoreCase);\n"
     "            if (!props.ContainsKey(nameof(MnemoKvEnabled)) && props.TryGetValue(LegacyKvPrefix + \"KvEnabled\", out var en)\n"
     "                && en.ValueKind is JsonValueKind.True or JsonValueKind.False)\n"
     "            {\n"
     "                MnemoKvEnabled = en.GetBoolean();\n"
     "            }\n"
     "            if (!props.ContainsKey(nameof(MnemoKvRamFraction)) && props.TryGetValue(LegacyKvPrefix + \"KvRamFraction\", out var fr)\n"
     "                && fr.ValueKind == JsonValueKind.Number)\n"
     "            {\n"
     "                MnemoKvRamFraction = fr.GetDouble();\n"
     "            }\n"
     "        }\n"
     "        catch (JsonException) { }\n"
     "    }\n\n"
     f"    /// <summary>The pre-v6.9 settings prefix of the KV options (\"{LEGACY}KvEnabled\", \"{LEGACY}KvRamFraction\").</summary>\n"
     f"    public const string LegacyKvPrefix = \"{LEGACY}\";\n\n"
     "    public void Save(string path)\n"),
])

patch("Core/RunPlanCalculator.cs", [
    ("                .Select(e => e.Key + \"=\" + e.Value);\n",
     "                // v6.9 renamed the variables (LLAMA_MNEMO_KV_*); the key keeps the old names so v6.8 prompt caches stay valid\n"
     "                .Select(e => e.Key.Replace(\"LLAMA_MNEMO_KV\", LegacyKvEnvPrefix, StringComparison.Ordinal) + \"=\" + e.Value);\n"),
    ("    /// <summary>Qwen4 built-in MTP (draft-mtp against its own MTP block) when the file has one and the engine supports it.</summary>\n",
     f"    /// <summary>The pre-v6.9 prefix of the KV variables, kept in prompt-cache keys.</summary>\n"
     f"    public const string LegacyKvEnvPrefix = \"LLAMA_MN\" + \"EME_KV\";\n\n"
     "    /// <summary>Qwen4 built-in MTP (draft-mtp against its own MTP block) when the file has one and the engine supports it.</summary>\n"),
])

p = A / "Core/EngineManager.cs"
t = p.read_bytes().decode("utf-8-sig")
assert t.count('Directory.EnumerateFiles(dir, "mnemo_kv_slab_*.bin")') == 1
t2 = t.replace('Directory.EnumerateFiles(dir, "mnemo_kv_slab_*.bin")',
               'Directory.EnumerateFiles(dir, "mnemo_kv_slab_*.bin")\n'
               '                    .Concat(Directory.EnumerateFiles(dir, "mn" + "eme_kv_slab_*.bin"))   // left by pre-v6.9 engines')
raw = p.read_bytes()
p.write_bytes((b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b"") + t2.encode("utf-8"))
print("patched Core/EngineManager.cs")
