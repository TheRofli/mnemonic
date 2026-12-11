"""mneme-kv -> mnemo-kv everywhere (code included): the library repo, mnemonic (engine sources, patches, app, docs) and the
engine source tree in third_party/llama.cpp. Case-preserving (mneme -> mnemo, Mneme -> Mnemo, MNEME -> MNEMO), paths too.
Kept on purpose: raw benchmark logs (docs/benchmarks/*), the experiments/ history, binary files, and the state magic
"MNKV" (no 'mneme' in it). usage: python rename_mnemo.py [--dry]"""
import os, re, subprocess, sys
from pathlib import Path

DRY = "--dry" in sys.argv
TEXT_EXT = {".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".js", ".html", ".css", ".py", ".ps1", ".md", ".txt", ".cmake", ".yml",
            ".yaml", ".json", ".jsonl", ".patch", ".svg", ".bat", ".cmd", ".csproj", ".fsx", ".sh", ".toml", ".cfg", ".in", ".ini",
            ".props", ".targets", ".sln", ".xml", ".gitignore", ""}
PAT = re.compile(r"mneme", re.IGNORECASE)

def fix(s: str) -> str:
    return PAT.sub(lambda m: m.group(0)[:-1] + ("O" if m.group(0)[-1] == "E" else "o"), s)

def is_text(p: Path) -> bool:
    return p.suffix.lower() in TEXT_EXT or p.name in ("CMakeLists.txt", "Makefile")

def skip(rel: str) -> bool:
    r = rel.replace("\\", "/")
    return r.startswith("experiments/") or "/benchmarks/" in "/" + r or r.startswith("docs/benchmarks/") or r.startswith("build")

def rewrite(p: Path) -> int:
    raw = p.read_bytes()
    try:
        t = raw.decode("utf-8")
    except UnicodeDecodeError:
        return 0
    n = len(PAT.findall(t))
    if n and not DRY:
        p.write_bytes(fix(t).encode("utf-8"))
    return n

def git_files(root: Path, untracked: bool = False):
    out = subprocess.run(["git", "-C", str(root), "ls-files"] + (["-o", "--exclude-standard"] if untracked else []),
                         capture_output=True, text=True, check=True).stdout.splitlines()
    return [f for f in out if f]

def rename_paths(root: Path, rels, tracked: bool):
    moved = 0
    # deepest first so a directory rename does not invalidate its children's paths
    for rel in sorted(rels, key=lambda r: -r.count("/")):
        new = fix(rel)
        if new == rel:
            continue
        src, dst = root / rel, root / new
        if not src.exists():
            continue
        moved += 1
        if DRY:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if tracked:
            subprocess.run(["git", "-C", str(root), "mv", rel, new], check=True)
        else:
            os.replace(src, dst)
    # drop directories left empty by the moves
    if not DRY:
        for d in sorted({(root / r).parent for r in rels}, key=lambda p: -len(p.parts)):
            if d.exists() and PAT.search(d.name) and not any(d.iterdir()):
                d.rmdir()
    return moved

def do_repo(root: Path, label: str):
    files = [f for f in git_files(root) if not skip(f)]
    n_txt = sum(rewrite(root / f) for f in files if is_text(root / f) and (root / f).exists())
    n_mv = rename_paths(root, files, tracked=True)
    print(f"{label}: {n_txt} replacements, {n_mv} paths renamed")

def do_llama(root: Path):
    changed = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.splitlines()
    untracked = [f for f in git_files(root, untracked=True) if not f.startswith("build")]
    n_txt = sum(rewrite(root / f) for f in changed + untracked if is_text(root / f) and (root / f).exists())
    n_mv = rename_paths(root, untracked, tracked=False)
    print(f"llama.cpp tree: {n_txt} replacements, {n_mv} paths renamed")

do_repo(Path(r"D:\Research\mneme-kv"), "library repo")
do_repo(Path(r"D:\Research\moe-ssd-cpu"), "mnemonic repo")
do_llama(Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp"))
