"""Build FR-Spec 65,536-row d2t MTP sidecar (mtp-Qwen4-35B-A3B-Q4_0-65k.gguf) from mtp-Qwen4-35B-A3B-Q4_0.gguf.
Zero re-quantization: extracts exact raw Q4_0 row bytes for 65,536 highest-frequency BPE + Cyrillic + special tokens,
shrinking output.weight from 272.8 MiB (248,320 rows) -> 72.0 MiB (65,536 rows, 3.79x smaller & faster Q4_0_8x8!).
"""
from __future__ import annotations

import struct
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\gguf-py")
import gguf

SRC = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\MTP\mtp-Qwen4-35B-A3B-Q4_0.gguf")
DST = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\MTP\mtp-Qwen4-35B-A3B-Q4_0-65k.gguf")
N_SHORT = 65536


def build_byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def select_d2t_ids(reader: gguf.GGUFReader, target_n: int = N_SHORT) -> np.ndarray:
    toks_f = reader.fields["tokenizer.ggml.tokens"]
    ttype_f = reader.fields["tokenizer.ggml.token_type"]
    n_vocab = len(toks_f.data)
    bdec = build_byte_decoder()

    special_ids = []
    cyrillic_ids = []
    for i in range(n_vocab):
        tt = int(ttype_f.parts[ttype_f.data[i]][0])
        if tt != 1:
            special_ids.append(i)
            continue
        if i >= 55000:
            s = bytes(toks_f.parts[toks_f.data[i]]).decode("utf-8", errors="ignore")
            try:
                raw = bytes(bdec[ch] for ch in s if ch in bdec)
                dec = raw.decode("utf-8", errors="ignore")
                if any("\u0400" <= ch <= "\u04ff" for ch in dec):
                    cyrillic_ids.append(i)
            except Exception:
                pass

    chosen = set(special_ids)
    # Keep top 8,000 most frequent Cyrillic tokens (lowest BPE IDs) so Russian prompts stay fast too
    for i in cyrillic_ids[:8000]:
        chosen.add(i)
    # Fill the remaining slots up to target_n with lowest-ID (highest-frequency) BPE tokens (English + code + bytes)
    for i in range(n_vocab):
        if len(chosen) >= target_n:
            break
        chosen.add(i)

    d2t = np.array(sorted(chosen), dtype=np.int64)
    assert len(d2t) == target_n, f"Expected {target_n}, got {len(d2t)}"
    print(
        f"[FR-Spec] Selected {len(d2t)} tokens: special={len(special_ids)}, "
        f"extra_cyrillic={min(8000, len(cyrillic_ids))}, core_BPE_max_id={int(d2t[target_n - len(special_ids) - min(8000, len(cyrillic_ids)) - 1])}",
        flush=True,
    )
    return d2t


def main() -> None:
    t0 = time.perf_counter()
    reader = gguf.GGUFReader(str(SRC))
    d2t = select_d2t_ids(reader, N_SHORT)

    arch = str(bytes(reader.fields["general.architecture"].parts[-1]), "utf-8")
    writer = gguf.GGUFWriter(str(DST), arch=arch)

    # Copy all KV metadata verbatim (preserving exact tokenizer & qwen4exp hparams!)
    for key, field in reader.fields.items():
        if key in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"):
            continue
        val_type = field.types[0]
        if val_type == gguf.GGUFValueType.ARRAY:
            sub_type = field.types[1]
            if sub_type == gguf.GGUFValueType.STRING:
                arr = [bytes(field.parts[idx]).decode("utf-8", errors="surrogateescape") for idx in field.data]
                writer.add_array(key, arr)
            else:
                arr = [field.parts[idx][0].item() for idx in field.data]
                writer.add_array(key, arr)
        elif val_type == gguf.GGUFValueType.STRING:
            s = bytes(field.parts[-1]).decode("utf-8", errors="surrogateescape")
            writer.add_string(key, s)
        elif val_type == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, int(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.INT64:
            writer.add_int64(key, int(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.UINT16:
            writer.add_uint16(key, int(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.INT16:
            writer.add_int16(key, int(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.UINT8:
            writer.add_uint8(key, int(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.INT8:
            writer.add_int8(key, int(field.parts[-1][0]))
        elif val_type == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, float(field.parts[-1][0]))

    # Add d2t tensor (I64 [N_SHORT])
    writer.add_tensor("d2t", d2t, raw_shape=(N_SHORT,), raw_dtype=gguf.GGMLQuantizationType.I64)

    # Copy all tensors; slice output.weight rows by d2t (raw Q4_0 bytes, zero requantization!)
    for t in reader.tensors:
        if t.name == "output.weight":
            n_vocab = int(t.shape[1])
            n_embd = int(t.shape[0])
            raw_u8 = np.frombuffer(t.data.tobytes(), dtype=np.uint8)
            row_bytes = raw_u8.size // n_vocab
            assert row_bytes * n_vocab == raw_u8.size, f"Bad row_bytes for {t.name}: {raw_u8.size} / {n_vocab}"
            rows_2d = raw_u8.reshape(n_vocab, row_bytes)
            sliced = np.ascontiguousarray(rows_2d[d2t])
            print(
                f"[FR-Spec] Sliced output.weight: ({n_embd}, {n_vocab}) {raw_u8.size/1024**2:.1f} MiB "
                f"-> ({n_embd}, {N_SHORT}) {sliced.nbytes/1024**2:.1f} MiB (type={t.tensor_type.name}, byte_shape={sliced.shape})",
                flush=True,
            )
            writer.add_tensor(t.name, sliced, raw_dtype=t.tensor_type)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Verify generated GGUF header tensor shapes and types against SRC
    ver = gguf.GGUFReader(str(DST))
    src_map = {t.name: t for t in reader.tensors}
    ver_map = {t.name: t for t in ver.tensors}
    assert "d2t" in ver_map, "Missing d2t tensor!"
    assert tuple(int(x) for x in ver_map["d2t"].shape) == (N_SHORT,), f"Bad d2t shape: {ver_map['d2t'].shape}"
    assert ver_map["d2t"].tensor_type == gguf.GGMLQuantizationType.I64, f"Bad d2t type: {ver_map['d2t'].tensor_type}"
    for name, st in src_map.items():
        vt = ver_map[name]
        assert vt.tensor_type == st.tensor_type, f"Type mismatch {name}: {vt.tensor_type} vs {st.tensor_type}"
        expected = (int(st.shape[0]), N_SHORT) if name == "output.weight" else tuple(int(x) for x in st.shape)
        actual = tuple(int(x) for x in vt.shape)
        assert actual == expected, f"Shape mismatch {name}: {actual} vs {expected}"
    print(f"[FR-Spec VERIFY] All {len(ver.tensors)} tensors match expected shapes & dtypes!", flush=True)

    dt = time.perf_counter() - t0
    print(
        f"[FR-Spec DONE] Wrote {DST} ({DST.stat().st_size/1024**2:.1f} MiB vs {SRC.stat().st_size/1024**2:.1f} MiB) in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
