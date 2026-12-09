cd D:\Research\moe-ssd-cpu\experiments\step27_vram_2026-12-09
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*gpu_bench.py*' }) { Start-Sleep 5 }
python -u gpu_vram_ub.py MiniCPM5 *> gpu_vram_ub_console.log
python -u gpu_bench.py MiniCPM5 arms=G_attn_kv,F_all_dense,A_cpu depths=0,8192,32768 *> gpu_bench_minicpm5_depth_console.log
python -u gpu_bench.py MiniCPM5 arms=C_lm_head,D_lm_router_shexp,E_512MB *> gpu_bench_minicpm5_fixed_console.log
python -u gpu_bench.py Qwen4 arms=C_lm_head,D_lm_router_shexp,G_attn_kv *> gpu_bench_qwen4_fixed_console.log
