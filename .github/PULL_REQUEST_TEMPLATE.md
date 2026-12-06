## Summary
Describe what this PR changes and why.

## Type of Change
- [ ] Bug fix
- [ ] Feature / UX improvement (`app/` or `mnemo.py`)
- [ ] C++ engine / Direct I/O / `mneme-kv` optimization (`experiments/step08_stage4_cpp/`)
- [ ] Documentation / Benchmarks

## Verification & Testing
- [ ] `dotnet test app\Tests\Mnemonic.Tests.csproj` passes (`100%` pass, `0` warnings) *(if `app/` touched)*
- [ ] Greedy bit-exactness verified via SHA-256 against Full-RAM reference *(if C++ engine touched)*
- [ ] Windows UI jitter verified (`0` frame drops `> 16.6 ms`) *(if runtime/threading touched)*
- [ ] No `.gguf`, `.exe`, `.dll`, `dist/`, `app/bin/`, `app/obj/`, or personal local paths committed
- [ ] All documentation links verified and no fabricated benchmark numbers introduced

## Contributor License Agreement
- [ ] I have read [CONTRIBUTING.md](https://github.com/TheRofli/mnemonic/blob/main/CONTRIBUTING.md) and [LICENSE](https://github.com/TheRofli/mnemonic/blob/main/LICENSE), and I agree to license my contribution under the Contributor Terms in `CONTRIBUTING.md`.
