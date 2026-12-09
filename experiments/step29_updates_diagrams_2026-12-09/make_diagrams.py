"""Draws the README how-it-works diagrams for mnemonic and mneme-kv (light + dark SVG)."""
import os, sys
from xml.sax.saxutils import escape

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(title="#1f2328", panel="#f6f8fa", panel_stroke="#d8dee4", panel_label="#59636e",
                  box="#ffffff", box_stroke="#c8d1da", box_title="#1f2328", box_sub="#59636e",
                  arrow="#8c959f", arrow_label="#59636e", hi_fill="#ddf4ff", hi_stroke="#0969da"),
    "dark": dict(title="#e6edf3", panel="#151b23", panel_stroke="#30363d", panel_label="#9198a1",
                 box="#0d1117", box_stroke="#3d444d", box_title="#e6edf3", box_sub="#9198a1",
                 arrow="#6e7681", arrow_label="#9198a1", hi_fill="#11233b", hi_stroke="#4493f8"),
}
W = 1000
COLW, GAP = 207, 28
COLX = [44 + i * (COLW + GAP) for i in range(4)]
CX = [x + COLW / 2 for x in COLX]
TITLE_FS, PANEL_FS, BOX_FS, SUB_FS, ARROW_FS = 20, 13.5, 15.5, 13, 12.5


def text_w(s, fs, bold=False):
    w = 0.0
    for ch in s:
        if ch in "il.,:;'|!()[] jtfr":
            w += 0.30
        elif ch in "mwMW":
            w += 0.84
        elif ch.isupper():
            w += 0.64
        elif ch.isdigit():
            w += 0.56
        elif ch in "≤≥→·–":
            w += 0.60
        else:
            w += 0.53
    return w * fs * (1.07 if bold else 1.0)


class D:
    def __init__(self, name, title, height):
        self.name, self.title, self.h, self.items, self.warn = name, title, height, [], []

    def panel(self, y, h, label, side="left", dashed=False):
        self.items.append(("panel", y, h, label, side, dashed))

    def box(self, col0, col1, y, h, title, subs, hi=False):
        x = COLX[col0]
        w = COLX[col1] + COLW - x
        for s in [title] + subs:
            fs, b = (BOX_FS, True) if s is title else (SUB_FS, False)
            if text_w(s, fs, b) > w - 18:
                self.warn.append(f"{self.name}: '{s}' too wide ({text_w(s, fs, b):.0f} > {w - 18})")
        self.items.append(("box", x, y, w, h, title, subs, hi))
        return (x, y, w, h)

    def arrow(self, pts, label=None, lx=None, ly=None, anchor="start", start=False, end=True):
        self.items.append(("arrow", pts, label, lx, ly, anchor, start, end))

    def line(self, pts):
        self.items.append(("arrow", pts, None, None, None, "start", False, False))

    def render(self, theme):
        t = THEMES[theme]
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h}" width="{W}" height="{self.h}" '
             f'role="img" aria-label="{escape(self.title)}" font-family="{escape(FONT)}">',
             f'<title>{escape(self.title)}</title>',
             '<defs><marker id="ah" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="9" markerHeight="9" '
             f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0.8 L10,5 L0,9.2 z" fill="{t["arrow"]}"/></marker></defs>',
             f'<text x="20" y="36" font-size="{TITLE_FS}" font-weight="700" fill="{t["title"]}">{escape(self.title)}</text>']
        for it in self.items:
            if it[0] == "panel":
                _, y, h, label, side, dashed = it
                dash = ' stroke-dasharray="6 5"' if dashed else ""
                o.append(f'<rect x="20" y="{y}" width="960" height="{h}" rx="12" fill="{t["panel"]}" stroke="{t["panel_stroke"]}" stroke-width="1.2"{dash}/>')
                if side == "left":
                    o.append(f'<text x="44" y="{y + 30}" font-size="{PANEL_FS}" font-weight="600" fill="{t["panel_label"]}">{escape(label)}</text>')
                else:
                    o.append(f'<text x="956" y="{y + 30}" text-anchor="end" font-size="{PANEL_FS}" font-weight="600" fill="{t["panel_label"]}">{escape(label)}</text>')
        for it in self.items:
            if it[0] == "arrow":
                _, pts, label, lx, ly, anchor, start, end = it
                if pts:
                    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
                    ms = ' marker-start="url(#ah)"' if start else ""
                    me = ' marker-end="url(#ah)"' if end else ""
                    o.append(f'<path d="{d}" fill="none" stroke="{t["arrow"]}" stroke-width="1.5"{ms}{me}/>')
                if label:
                    for i, line in enumerate(label if isinstance(label, list) else [label]):
                        o.append(f'<text x="{lx}" y="{ly + i * 16}" text-anchor="{anchor}" font-size="{ARROW_FS}" fill="{t["arrow_label"]}">{escape(line)}</text>')
        for it in self.items:
            if it[0] == "box":
                _, x, y, w, h, title, subs, hi = it
                fill, stroke, sw = (t["hi_fill"], t["hi_stroke"], 2) if hi else (t["box"], t["box_stroke"], 1.2)
                o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
                n = len(subs)
                top = y + (h - (20 + 18 * n)) / 2
                cx = x + w / 2
                o.append(f'<text x="{cx}" y="{top + 15:.1f}" text-anchor="middle" font-size="{BOX_FS}" font-weight="700" fill="{t["box_title"]}">{escape(title)}</text>')
                for i, s in enumerate(subs):
                    o.append(f'<text x="{cx}" y="{top + 37 + 18 * i:.1f}" text-anchor="middle" font-size="{SUB_FS}" fill="{t["box_sub"]}">{escape(s)}</text>')
        o.append("</svg>")
        return "\n".join(o) + "\n"


def bus(d, cols_from, col_to, y_bus, y_top, label):
    """Lines from the tops of several boxes to one box, like a bus."""
    for c in cols_from:
        d.line([(CX[c], y_top), (CX[c], y_bus)])
    d.line([(CX[min(cols_from)], y_bus), (CX[col_to], y_bus)])
    d.arrow([(CX[col_to], y_bus), (CX[col_to], y_top)])
    d.items.append(("arrow", [], label, CX[col_to] - 14, y_bus - 8, "end", False, False))


def h_arrow(d, c_from, c_to, y):
    if c_to > c_from:
        d.arrow([(COLX[c_from] + COLW, y), (COLX[c_to], y)])
    else:
        d.arrow([(COLX[c_from], y), (COLX[c_to] + COLW, y)])


# ---------- mnemonic: where everything lives ----------
def mnemonic_tiers():
    d = D("mnemonic-where-it-lives", "Hot weights stay in RAM, cold experts stream from NVMe", 662)
    d.panel(60, 160, "GPU · optional (GPU Assist), never more than 2 GB of VRAM", dashed=True)
    d.box(0, 1, 108, 90, "LITE · PROMPT", ["≤ 0.4 / 0.75 GB: the prompt is read on the GPU,", "the weights stream through batch by batch"])
    d.box(2, 3, 108, 90, "GENERATE · MAX", ["≤ 1.5 / 2 GB: attention, router, shared expert", "and the KV cache stay in VRAM"])
    d.panel(248, 192, "RAM · a fixed budget you set (5.6–9.3 GiB in SSD mode)")
    y = 328
    d.box(0, 0, y, 90, "Dense weights", ["attention, router, shared", "expert: used every token"])
    d.box(1, 1, y, 90, "Expert pool", ["hot routed experts, fixed", "LFU pool, pre-pinned (.prof)"])
    d.box(2, 2, y, 90, "KV cache · mneme-kv", ["sparse attention over", "pages, 4K–256K context"])
    d.box(3, 3, y, 90, "CPU threads", ["4–5 threads, AVX2 kernels;", "the desktop stays smooth"], hi=True)
    bus(d, [0, 1, 2], 3, 310, y, "read every token")
    d.panel(468, 174, "NVMe SSD", side="right")
    y2 = 530
    d.box(1, 1, y2, 90, "GGUF model file", ["unmodified; holds every", "routed expert"])
    d.box(2, 2, y2, 90, "KV pages · prompt cache", ["cold KV pages and saved", "agent prompts"])
    d.arrow([(CX[1], y2), (CX[1], y + 90)], ["cold experts on a miss:", "Direct I/O, up to 2.36 GB/s"], CX[1] - 12, 491, "end")
    d.arrow([(CX[2], y2), (CX[2], y + 90)], ["evict / load pages,", "save / restore prompts"], CX[2] + 12, 491, "start", start=True)
    return d


# ---------- mnemonic: one layer of one token ----------
def mnemonic_token():
    d = D("mnemonic-one-token", "One layer of one token", 648)
    d.panel(60, 178, "Attention and routing · on the CPU, or on the GPU with GENERATE / MAX")
    y = 108
    d.box(0, 0, y, 108, "Hidden state", ["the token's vector from", "the previous layer"])
    d.box(1, 1, y, 108, "Attention", ["mneme-kv reads only", "the pages that matter"])
    d.box(2, 2, y, 108, "Router", ["scores every expert,", "keeps the top k"])
    d.box(3, 3, y, 108, "Mode", ["Lossless: all k run", "Balanced: weak tail dropped", "Turbo: cold tail dropped too"])
    for c in range(3):
        h_arrow(d, c, c + 1, y + 54)
    d.panel(266, 160, "Routed experts · always on the CPU, from RAM")
    y2 = 314
    d.box(3, 3, y2, 90, "Expert pool", ["hot experts in RAM:", "most lookups hit here"], hi=True)
    d.box(2, 2, y2, 90, "Compute", ["4–5 CPU threads,", "AVX2 Q4_K / Q3_K kernels"])
    d.box(1, 1, y2, 90, "Weighted sum", ["router-weighted sum,", "plus any shared expert"])
    d.box(0, 0, y2, 90, "Next layer", ["same steps for every layer,", "then the next token"])
    d.arrow([(CX[3], y + 108), (CX[3], y2)], "chosen experts", CX[3] - 12, 291, "end")
    for c in (3, 2, 1):
        h_arrow(d, c, c - 1, y2 + 45)
    d.panel(454, 174, "NVMe SSD")
    y3 = 516
    d.box(3, 3, y3, 90, "GGUF model file", ["unmodified; holds every", "routed expert"])
    d.arrow([(CX[3], y3), (CX[3], y2 + 90)], ["on a miss: read with Direct I/O,", "the LFU pool keeps the expert"], CX[3] - 12, 477, "end")
    return d


# ---------- mneme-kv: where the KV cache lives ----------
def kv_tiers():
    d = D("mneme-kv-where-it-lives", "A fixed set of KV pages in RAM, the rest on NVMe", 474)
    d.panel(60, 192, "RAM · per layer, the same size at any context length")
    y = 140
    d.box(0, 0, y, 90, "Page index", ["min / max K per 32-token", "page, 8-page superblocks"])
    d.box(1, 1, y, 90, "Pinned pages", ["first 64 and last 128", "tokens, always attended"])
    d.box(2, 2, y, 90, "Hot page pool", ["≤ 256 pages in K8V4,", "LRU or S3-FIFO"])
    d.box(3, 3, y, 90, "Attention kernel", ["picks 64–144 pages,", "AVX2 on the CPU threads"], hi=True)
    bus(d, [0, 1, 2], 3, 122, y, "read every step")
    d.panel(280, 174, "NVMe SSD")
    y2 = 342
    d.box(0, 0, y2, 90, "Saved state", ["whole cache incl. NVMe", "pages, restored bit-exact"])
    d.box(2, 2, y2, 90, "Cold pages", ["all other pages, K8V4,", "one Direct I/O slab file"])
    d.arrow([(CX[0], y2), (CX[0], 252)], ["save / load", "the whole cache"], CX[0] + 12, 305, "start", start=True)
    d.arrow([(CX[2], y2), (CX[2], y + 90)], ["evict / load,", "prefetch for layer + 1"], CX[2] + 12, 305, "start", start=True)
    return d


# ---------- mneme-kv: one decode step ----------
def kv_step():
    d = D("mneme-kv-decode-step", "One decode step in one layer", 478)
    d.panel(60, 210, "Pick pages")
    y = 140
    d.box(0, 0, y, 108, "q from the model", ["one query per head,", "after RoPE"])
    d.box(1, 1, y, 108, "Reuse?", ["reuse picks from ≤ 4 steps", "ago if q barely moved:", "cos ≥ 0.85, each head ≥ 0.70"])
    d.box(2, 2, y, 108, "Score pages", ["q against min / max K", "of every page; superblocks", "first at ≥ 32K"])
    d.box(3, 3, y, 108, "Select", ["top pages to ~90% of each", "head's mass, 96 → 144;", "anchors, sinks, recent in"], hi=True)
    for c in range(3):
        h_arrow(d, c, c + 1, y + 54)
    d.line([(CX[1], y), (CX[1], 120)])
    d.line([(CX[1], 120), (CX[3], 120)])
    d.arrow([(CX[3], 120), (CX[3], y)])
    d.items.append(("arrow", [], "reused: no scoring", (CX[2] + CX[3]) / 2, 112, "middle", False, False))
    d.panel(298, 160, "Attend")
    y2 = 346
    d.box(3, 3, y2, 90, "Fetch", ["pages in RAM used as is;", "misses read from NVMe"])
    d.box(2, 2, y2, 90, "Attend", ["exact attention over the", "picked pages (K8V4, AVX2)"])
    d.box(1, 1, y2, 90, "Prefetch layer + 1", ["async NVMe reads", "overlap the MoE"])
    d.box(0, 0, y2, 90, "Output", ["back to the model", "for this layer's MoE"])
    d.arrow([(CX[3], y + 108), (CX[3], y2)], "picked pages", CX[3] - 12, 322, "end")
    for c in (3, 2, 1):
        h_arrow(d, c, c - 1, y2 + 45)
    return d


if __name__ == "__main__":
    out_mn, out_kv = sys.argv[1], sys.argv[2]
    warn = []
    for d, out in ((mnemonic_tiers(), out_mn), (mnemonic_token(), out_mn), (kv_tiers(), out_kv), (kv_step(), out_kv)):
        os.makedirs(out, exist_ok=True)
        for th in THEMES:
            p = os.path.join(out, f"{d.name}-{th}.svg")
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(d.render(th))
            print("wrote", p)
        warn += d.warn
    print("\n".join(warn) if warn else "all text fits (estimate)")
