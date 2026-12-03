## New in v0.2.1

- **RTX 30 support in the installer (experimental).** The prebuilt engine now includes RTX 30 code. It compiles but
  **has not been run on an RTX 30 under Windows**; please report how it goes. Based on #1 by @BonnyMT.

## v0.2.0

- **GSQ-RCO weights.** Pick **Weights: GSQ-RCO IQ3_S** in the installer (or `--weights gsq`) to run ISTA-DASLab's
  GGUF: ~180 tok/s in the author's everyday chat on an RTX 4070 SUPER, ~12 GB download. Text only, no abliteration;
  quill has not measured its quality (KLD).
- Merged #1 by @BonnyMT: Linux builds and RTX 30 support,
  `--reasoning-effort`, and `/props` and `/slots` endpoints.
- The default is still the original weights.

**Updating:** close the Inkling server window, run an installer, keep the same folder, pick your weights and click
**Update / repair**. Downloaded models are kept.

---

**Inkling 2 Mini, local, on Windows + NVIDIA.** Confirmed on an RTX 40 with 12 GB + 32 GB RAM: 100+ tok/s decode,
600k context.

1. Download **Inkling-Setup-Original.exe** or **Inkling-Setup.exe** and run it. SmartScreen may warn about an unsigned program: choose
   *More info → Run anyway*.
2. It checks your hardware, picks the settings, and downloads the models (~20 GB, verified), the engine and cuBLAS.
3. Start **Inkling** from the Start menu. The chat opens at http://127.0.0.1:8003/.

Different hardware (RTX 30 (experimental), RTX 50, 16–32 GB GPUs, less RAM)? See the verdict in the installer, and point a coding agent
at AGENTS.md.

| File | What |
|---|---|
| `Inkling-Setup.exe` | Installer, launcher, settings and uninstaller (one program) |
| `Inkling-Setup-Original.exe` | The same program with abliteration switched off |
| `inkling-cli.exe` | The same program for terminals, scripts and coding agents (`inkling-cli detect --json`) |
| `quill-engine-win64-cuda13-sm86-sm89-sm120a.zip` | The engine for RTX 30 (experimental), 40 and 50. The installer downloads it for you. |
| `SHA256SUMS.txt` | Checksums. The installer verifies the engine against them. |
