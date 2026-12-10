# engine/kv_in_ram.patch: the step32b engine changes (recurrent states with their GPU layer under -nkvo via LLAMA_RS_OFFLOAD,
# QSA indexer-cache ops on the CPU under -nkvo) against the engine source before them (applied after decode_sync.patch)
$ErrorActionPreference = 'Stop'
$d = 'D:\Research\moe-ssd-cpu\experiments\step32_partial_offload_2026-12-10'
$ll = 'D:\Research\moe-ssd-cpu\third_party\llama.cpp'
# baselines: llama-memory-recurrent.cpp is unchanged by earlier patches (git HEAD); qwen4exp.cpp = current minus these edits
Push-Location $ll
$rec = (& git show HEAD:src/llama-memory-recurrent.cpp) -join "`r`n"   # the working tree is CRLF
Pop-Location
[IO.File]::WriteAllText("$d\_orig_llama-memory-recurrent.cpp", $rec + "`r`n", (New-Object Text.UTF8Encoding($false)))
$q = [IO.File]::ReadAllText("$ll\src\models\qwen4exp.cpp")
$blockStart = $q.IndexOf('    // mnemonic: with the KV cache kept in RAM (-nkvo) the indexer cache is in RAM too')
$blockEnd = $q.IndexOf('    // cache rows store raw key | pooled key', $blockStart)
$q = $q.Remove($blockStart, $blockEnd - $blockStart)
$q = $q.Replace('ggml_build_forward_expand(gf, on_cpu(mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il)));', 'ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));')
$q = $q.Replace('ggml_tensor * rows = on_cpu(kpool_cache.gather_key_gate(inp_kpool->new_pool_flat));', 'ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);')
$q = $q.Replace('ggml_build_forward_expand(gf, on_cpu(kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep)));', 'ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));')
$q = $q.Replace('ggml_tensor * pooled = on_cpu(kpool_cache.gather_pooled(inp_kpool->pool_cells));', 'ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);')
$q = $q.Replace('ggml_tensor * score = on_cpu(ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask)); // [n_pool, n_tokens]', 'ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]')
$q = $q.Replace('ggml_tensor * top_k = on_cpu(ggml_top_k(ctx0, score, n_top_pool)); // [n_top_pool, n_tokens], unordered', 'ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered')
if ($q.Contains('on_cpu')) { throw 'baseline still contains on_cpu' }
[IO.File]::WriteAllText("$d\_orig_qwen4exp.cpp", $q, (New-Object Text.UTF8Encoding($false)))
$tmp = Join-Path $env:TEMP 'mnemo_patch_step32'
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
$files = @(@('_orig_llama-memory-recurrent.cpp', 'src/llama-memory-recurrent.cpp'), @('_orig_qwen4exp.cpp', 'src/models/qwen4exp.cpp'))
foreach ($f in $files) {
    $a = Join-Path $tmp ('a/' + $f[1]); $b = Join-Path $tmp ('b/' + $f[1])
    New-Item -ItemType Directory -Force (Split-Path $a) | Out-Null; New-Item -ItemType Directory -Force (Split-Path $b) | Out-Null
    Copy-Item (Join-Path $d $f[0]) $a; Copy-Item (Join-Path $ll $f[1]) $b
}
Push-Location $tmp
$out = & git -c core.autocrlf=false diff --no-index --no-prefix a b
Pop-Location
[IO.File]::WriteAllText('D:\Research\moe-ssd-cpu\engine\kv_in_ram.patch', (($out -join "`n") + "`n"), (New-Object Text.UTF8Encoding($false)))
Push-Location $ll
git apply -R --check --ignore-whitespace D:\Research\moe-ssd-cpu\engine\kv_in_ram.patch
if ($LASTEXITCODE -eq 0) { "reverse-apply check on the current engine source: OK" } else { "reverse-apply check FAILED" }
Pop-Location
(Get-Content D:\Research\moe-ssd-cpu\engine\kv_in_ram.patch | Select-String '^(diff|\+\+\+|---) ').Line
"lines: " + (Get-Content D:\Research\moe-ssd-cpu\engine\kv_in_ram.patch).Count
