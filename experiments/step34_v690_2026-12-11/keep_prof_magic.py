"""The expert-profile file header is a format magic, not the library's name: profiles written by v5..v6.8 start with
MNEME_PROF_V1. Keep writing it and accept both spellings on load."""
from pathlib import Path
OLD = "MN" + "EME_PROF_V1"
for p in [Path(r"D:\Research\moe-ssd-cpu\engine\ggml-moe-ssd.cpp"),
          Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\ggml\src\ggml-cpu\ggml-moe-ssd.cpp")]:
    raw = p.read_bytes()
    t = raw.decode("utf-8")
    nl = "\r\n" if "\r\n" in t else "\n"
    a = 'std::fprintf(fp, "MNEMO_PROF_V1 %d %d\\n", n_written_layers, max_exp);'
    b = 'std::strcmp(header, "MNEMO_PROF_V1") != 0) {'
    assert t.count(a) == 1 and t.count(b) == 1, p
    t = t.replace(a, f'std::fprintf(fp, "{OLD} %d %d\\n", n_written_layers, max_exp);  // file-format magic, unchanged since v5')
    t = t.replace(b, f'(std::strcmp(header, "{OLD}") != 0 && std::strcmp(header, "MNEMO_PROF_V1") != 0)) {{')
    p.write_bytes(t.encode("utf-8"))
    print("ok", p)
