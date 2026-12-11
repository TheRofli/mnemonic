| Run | Plan | Gen tok/s | Prompt tok/s | Prompt tokens | Peak RAM GiB | VRAM MiB | NVMe MiB/token | Turns (gen tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `M_ssd@short` | cpu | 20.80 | 141.2 | 2065 | 5.98 | 0 |  | 19.2 / 21.0 / 20.9 / 20.6 |
| `M_ssd@32` | cpu | 11.95 | 98.4 | 31758 | 5.89 | 0 | 26.9 | 11.2 / 10.9 / 12.4 / 12.5 |
| `M_ssd@128` | cpu | 11.06 | 97.7 | 130062 | 6.02 | 0 | 28.76 | 11.0 / 11.4 / 11.6 / 10.2 |
| `M_ram@short` | cpu | 23.45 | 140.8 | 2065 | 8.36 | 0 |  | 22.8 / 24.0 / 23.1 / 23.3 |
| `M_ram@32` | cpu | 12.77 | 101.4 | 31758 | 8.31 | 0 | 0.0 | 12.3 / 12.1 / 13.1 / 13.1 |
| `M_ram@128` | cpu | 11.80 | 105.9 | 130062 | 8.49 | 0 | 0.0 | 11.9 / 11.9 / 12.5 / 11.0 |
| `M_lite@short` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 23.11 | 335.5 | 2065 | 8.31 | 282 |  | 23.0 / 22.7 / 23.3 / 23.3 |
| `M_lite@32` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 13.21 | 168.7 | 31758 | 8.34 | 282 | 0.0 | 13.1 / 12.9 / 13.6 / 13.1 |
| `M_prompt@short` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 22.89 | 452.9 | 2065 | 8.40 | 432 |  | 23.0 / 22.2 / 23.3 / 23.1 |
| `M_prompt@32` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 13.11 | 190.8 | 31758 | 8.48 | 432 | 0.0 | 13.0 / 12.4 / 13.4 / 13.5 |
| `M_gen@short` | dense preset 2 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 41.10 | 2035.9 | 2065 | 7.84 | 1453 |  | 39.9 / 41.3 / 40.9 / 41.1 |
| `M_gen@32` | dense preset 2 ub 512 layers 0 kvOnGpu false kv q8_0 kvGpuLayers 14 | 15.57 | 357.1 | 31758 | 7.85 | 1644 | 0.0 | 18.6 / 15.3 / 15.7 / 15.8 |
| `M_max@short` | dense preset 3 ub 2048 layers 0 kvOnGpu true kv q8_0 kvGpuLayers 0 | 40.42 | 2696.7 | 2065 | 8.05 | 1490 |  | 39.9 / 40.8 / 40.5 / 40.0 |
| `M_max@32` | dense preset 3 ub 1024 layers 0 kvOnGpu true kv q8_0 kvGpuLayers 0 | 31.59 | 1891.8 | 31758 | 8.01 | 2023 | 0.0 | 37.2 / 33.4 / 31.6 / 29.8 |
| `M_max@128` | dense preset 3 ub 512 layers 0 kvOnGpu false kv q8_0 kvGpuLayers 7 | 13.10 | 235.6 | 130062 | 8.23 | 2075 | 0.0 | 13.4 / 12.2 / 13.6 / 13.5 |
| `Q_ssd@short` | cpu | 12.28 | 76.9 | 2066 | 10.90 | 0 |  | 13.3 / 12.7 / 11.4 / 12.8 |
| `Q_ssd@32` | cpu | 12.31 | 62.4 | 31759 | 11.39 | 0 | 18.26 | 11.7 / 12.1 / 12.4 / 12.4 |
| `Q_ssd@128` | cpu | 10.53 | 51.2 | 130063 | 15.23 | 0 | 14.06 | 10.6 / 10.4 / 10.9 / 10.2 |
| `Q_ram@short` | cpu | 13.66 | 81.9 | 2066 | 17.82 | 0 |  | 14.9 / 13.7 / 12.7 / 14.5 |
| `Q_ram@32` | cpu | 13.45 | 70.7 | 31759 | 18.36 | 0 | 0.0 | 13.4 / 13.6 / 13.2 / 13.6 |
| `Q_ram@128` | cpu | 10.54 | 53.4 | 130063 | 21.87 | 0 | 0.0 | 11.3 / 10.3 / 11.1 / 10.2 |
| `Q_lite@short` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 15.57 | 336.8 | 2066 | 17.47 | 335 |  | 14.4 / 15.9 / 15.3 / 15.5 |
| `Q_lite@32` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 13.53 | 186.5 | 31759 | 18.43 | 523 | 0.01 | 13.8 / 12.9 / 14.0 / 13.7 |
| `Q_prompt@short` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 14.86 | 604.0 | 2066 | 17.52 | 531 |  | 15.8 / 13.9 / 15.2 / 15.5 |
| `Q_prompt@32` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 13.74 | 245.2 | 31759 | 18.45 | 499 | 0.01 | 14.2 / 13.2 / 14.0 / 14.1 |
| `Q_gen@short` | dense preset 2 ub 512 layers 11 kvOnGpu false kv f16 kvGpuLayers 0 | 17.12 | 458.4 | 2066 | 16.61 | 1314 |  | 18.5 / 16.2 / 17.1 / 18.0 |
| `Q_gen@32` | dense preset 2 ub 512 layers 11 kvOnGpu false kv f16 kvGpuLayers 0 | 8.09 | 247.8 | 31759 | 17.62 | 1315 | 0.01 | 8.7 / 8.0 / 8.4 / 7.9 |
| `Q_max@short` | dense preset 3 ub 512 layers 34 kvOnGpu true kv f16 kvGpuLayers 0 | 29.80 | 790.8 | 2066 | 15.77 | 2183 |  | 30.3 / 29.9 / 30.1 / 29.4 |
| `Q_max@32` | dense preset 3 ub 512 layers 36 kvOnGpu false kv f16 kvGpuLayers 0 | 10.20 | 257.1 | 31759 | 16.75 | 2258 | 0.0 | 11.1 / 9.8 / 10.5 / 10.2 |
| `Q_max@128` | dense preset 3 ub 512 layers 36 kvOnGpu false kv f16 kvGpuLayers 0 | 4.03 | 95.7 | 130063 | 21.21 | 2276 | 0.0 | 3.6 / 3.8 / 4.2 / 4.1 |
