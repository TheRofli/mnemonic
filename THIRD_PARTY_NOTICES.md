# Third-Party Notices

`mnemonic` builds upon and redistributes patched binaries/patches derived from open-source third-party projects. All third-party components retain their original licenses and copyright notices.

---

## 1. `llama.cpp` & `ggml` (MIT License)

The C++ patches (`engine/moe_ssd_llama_b12499.patch`, `minicpm5-moe.cpp`, `llama-mneme-kv.*`), engine integration, and compiled `llama-server` / `llama-cli` / `llama-quantize` binaries distributed in GitHub Releases are derived from [**ggml-org/llama.cpp**](https://github.com/ggml-org/llama.cpp).

```text
MIT License

Copyright (c) 2023-2026 The ggml authors (Georgi Gerganov and contributors)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. `mneme-kv` (MIT License)

The embedded sparse KV-cache library (`engine/mneme_kv/`) is from [**TheRofli/mneme-kv**](https://github.com/TheRofli/mneme-kv), licensed under the MIT License (`Copyright (c) 2026 TheRofli`).

---

## 3. Desktop App Runtime Components (Portable & Installer Releases)

Prebuilt Windows desktop releases (`mnemonic-setup-*.exe` and `mnemonic-win64-*.zip`) bundle the following runtime components under their respective licenses:

- **.NET 9 Runtime & Libraries** — MIT License, Copyright (c) .NET Foundation and Contributors (https://github.com/dotnet/runtime).
- **Microsoft Edge WebView2 SDK** — Microsoft WebView2 SDK License (https://www.nuget.org/packages/Microsoft.Web.WebView2).
- **Microsoft Visual C++ / OpenMP Redistributable DLLs** (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `libomp140.x86_64.dll`) — redistributed under the Visual Studio Redistributable License terms.
- **Vulkan headers** (`Vulkan-Headers` / `Vulkan-Hpp`, compiled into the `*-vulkan.exe` GPU Assist engines) — Apache-2.0 OR MIT, Copyright (c) 2015-2026 The Khronos Group Inc. (https://github.com/KhronosGroup/Vulkan-Headers). The Vulkan loader (`vulkan-1.dll`) is not redistributed; it comes with the GPU driver.
