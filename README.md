### 🎧 Speech-Only Rendering Pipeline

<p align="center">
  <img src="logo/stemsilver_logo.svg" width="190" alt="Stemsilver logo" style="background-color:#fafdff;padding:12px;border-radius:18px;box-shadow:0 4px 18px rgba(0,0,0,0.12);">
</p>

This repo contains an end-to-end pipeline for removing backing music from TTS outputs using HTDemucs-FT, MDX-Extra-Q, DNS64 denoiser, beta-Wiener post-masking, and LUFS normalization.

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=ffffff">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=ffffff">
  <img alt="Bash" src="https://img.shields.io/badge/Bash-scripts-4EAA25?style=for-the-badge&logo=gnubash&logoColor=ffffff">
  <img alt="ffmpeg" src="https://img.shields.io/badge/ffmpeg-post-0A7B1D?style=for-the-badge&logo=ffmpeg&logoColor=ffffff">
  <img alt="Mermaid" src="https://img.shields.io/badge/Docs-Mermaid-00B4B6?style=for-the-badge&logo=markdown&logoColor=ffffff">
</p>

| Layer | Stack | Highlights |
|-------|-------|------------|
| Separation | Python 3.10 · PyTorch 2.5 · Torchaudio · Demucs/MDX | GPU-accelerated hybrid masking with HTDemucs-FT + MDX-Extra-Q |
| Enhancement | DNS64 · Beta-Wiener · ffmpeg | Speech denoising + LUFS shaping |
| Tooling | Bash · Git LFS · Mermaid docs | Batch scripts, Colab notebooks, narrative docs |

#### Contents
- [Layout](#-layout)
- [Colab heavy run](#colab-heavy-run)
- [Core Idea](#-core-idea)
- [Usage Cheatsheet](#-usage-cheatsheet)
- [Quick Listen](#-quick-listen)
- [Pipeline Highlights & Metrics](#-pipeline)
- [Improvement roadmap](#-todo-roadmap)

### Colab Heavy Run

| Parameter | Value | Why |
|-----------|-------|-----|
| `--shifts` | 100 | Maximizes HTDemucs equivariant averaging to suppress music beds |
| `--segment` | 7 sec | Keeps within Transformer context window while fitting in Colab GPU RAM |
| `--overlap` | 0.95 | Dense overlap to avoid stitching artefacts |
| Runtime | ≈45 min on Colab A100 | Includes upload/download overhead |

Outputs are stored under `google_colab_runned/` (`hevay_work.ipynb` notebook + `separated_audio_htdemucs_ft_optimized/`).

**Quick listen (Colab run):**

| Stem | Player |
|------|--------|
| text_batched_generated.wav | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/google_colab_runned/separated_audio_htdemucs_ft_optimized/htdemucs_ft/text_batched_generated/text_batched_generated.wav) |
| music_combined_optimized.wav | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/google_colab_runned/separated_audio_htdemucs_ft_optimized/htdemucs_ft/text_batched_generated/music_combined_optimized.wav) |
| vocals.wav | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/google_colab_runned/separated_audio_htdemucs_ft_optimized/htdemucs_ft/text_batched_generated/vocals.wav) |

---

#### 🗂️ Layout
```text
.
├── artifacts/
├── config/
├── data/
├── notebooks/
├── report/
├── scripts/
├── pipeline.py
├── evaluate.py
├── run.sh
└── requirements.txt
```

---

#### 🧠 Core Idea
We treat each separator as providing a soft ratio mask. For separator $i$ with vocal magnitude $V_i$ and accompaniment magnitude $A_i$, we build a fused mask on the mixture STFT $X$:
$$M_\text{fused}(f,t) = \max_i \left( \frac{|V_i(f,t)|^2}{|V_i(f,t)|^2 + |A_i(f,t)|^2 + \varepsilon} \right), \qquad \hat{V}=M_\text{fused}\cdot X$$

---

#### ⚙️ Usage Cheatsheet
| Task | Command |
|------|---------|
| Create venv + install deps | `python3.10 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt` |
| Pilot run | `bash run.sh` |
| Fast preview run (single MDX, no eval) | `bash run_light.sh` |
| Sub-10 s speech-only run (center mask) | `bash run_fast.sh` |
| Batch WAVs | `python -m scripts.batch_process --config config/best_pipeline.yaml --in-dir data/batch/outputs --pattern '**/*.wav' --out-dir artifacts/cleaned` |
| Evaluate a pair | `python evaluate.py --config config/best_pipeline.yaml --out-dir artifacts/eval` |

> `config/light_pipeline.yaml` backs `run_light.sh`. It keeps only a single MDX-Extra-Q pass plus gain staging, so it is suited for <10 s quick checks but trades off ultimate quality.

---

#### 🔊 Quick Listen
| Original mix | Clean render |
|--------------|--------------|
| [▶️ Listen](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/data/text_batched_generated.wav) | [▶️ Listen](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/artifacts/text_batched_generated__speech_only.wav) |

**Batch comparisons:**

| File | Raw | Cleaned |
|------|-----|---------|
| 1.5b_text_generated | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/1.5b_text_generated.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/1.5b_text_generated__speech_only.wav) |
| 2p_goat_generated | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/2p_goat_generated.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/2p_goat_generated__speech_only.wav) |
| 7b_text_generated | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/7b_text_generated.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/7b_text_generated__speech_only.wav) |
| text_generated_compiled | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/text_generated_compiled.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/text_generated_compiled__speech_only.wav) |
| sequential/text_generated | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/sequential/text_generated.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/sequential/text_generated__speech_only.wav) |
| batched/text_batched_generated | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/batched/text_batched_generated.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/batched/text_batched_generated__speech_only.wav) |
| no_seed/text_batched_generated | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/no_seed/text_batched_generated.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/no_seed/text_batched_generated__speech_only.wav) |
| seed_42_run1/text_batched_generated | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/seed_42_run1/text_batched_generated.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/seed_42_run1/text_batched_generated__speech_only.wav) |
| seed_42_run2/text_batched_generated | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/raw/outputs/seed_42_run2/text_batched_generated.wav) | [▶️](https://gabalpha.github.io/read-audio/?p=https://raw.githubusercontent.com/ismailsakci-coop/stemsilver/main/proceed/seed_42_run2/text_batched_generated__speech_only.wav) |

---

#### ⚡ Fast Center Mask Path
- `config/fast_center_pipeline.yaml` keeps everything in numpy/STFT land and replaces Demucs/MDX with a mid-side ratio mask plus Wiener post-filtering, so a 60 s clip renders in ≈9 s on CPU.
- `bash run_fast.sh` wires that config; tweak `separation.center_mask.*` to trade aggressiveness (`power`, `side_suppression_db`) against speech timbre.
- Enhancement and evaluation are bypassed for speed, but LUFS staging and EQ remain identical to the heavier pipelines so quality stays predictable when you swap configs later.

#### 📦 Pipeline
| Stage | Components | Outcome |
|-------|------------|---------|
| Stage A | HTDemucs-FT (4 shifts, 6 s), MDX-Extra-Q | Dual models, max-fused ratio masks applied to mix |
| Stage B | DNS64 denoiser (35 % wet, 5 % dry blend) | Removes residual music/hiss, keeps room tone |
| Post | Beta-Wiener (β=1.5), 70 Hz HPF, 12 kHz shelf, LUFS | Clean polish at −16 LUFS / −1 dBTP |
| Evaluation | Whisper large-v3, STOI, SI-SDR, PANNs | Objective proof: speech intact, music suppressed |

```mermaid
flowchart LR
  M((Mixture WAV)) --> |Loudnorm -23 LUFS| P1([Preprocess]) --> P2([HTDemucs-FT])
  P2 -->|ratio mask| F((Fusion))
  MDX([MDX-Extra-Q]) -->|ratio mask| F
  F --> D([DNS64 + Beta-Wiener]) --> PP([EQ + LUFS -16]) --> OUT((Speech-only WAV))
  OUT --> EVAL([Whisper / STOI / SI-SDR])

  classDef default fill:#edf2f4,stroke:#2b2d42,stroke-width:2px,color:#2b2d42;
  classDef io fill:#8d99ae,stroke:#2b2d42,color:#ffffff,stroke-width:2px;
  classDef core fill:#a2d2ff,stroke:#023047,color:#023047;
  classDef post fill:#ffc8dd,stroke:#b8306b,color:#3a0d2c;
  classDef eval fill:#cdb4db,stroke:#6d597a,color:#2b2d42;

  class M,OUT io;
  class P2,MDX,F core;
  class D,PP post;
  class EVAL eval;
```

#### 📊 Telemetry Snapshot

**Input ↦ Output audio**

| Item | Path | Details (metrics source) |
|------|------|--------------------------|
| Input mix | `data/text_batched_generated.wav` | 79.33 s @ 24 kHz, −26.0 LUFS, Whisper detects EN with 0.9997 prob (`artifacts/eval/metrics.json`) |
| Speech-only render | `artifacts/text_batched_generated__speech_only.wav` | 79.33 s @ 44.1 kHz, −16.3 LUFS, LUFS staged at −23 → −16 (`artifacts/text_batched_generated__metadata.json`) |
| AB snippets | `artifacts/ab/text_batched_generated__segment{1..3}_{orig,clean}.wav` | Vocal-heavy 10 s slices for instant A/B sign-off |

**What the pipeline does (concrete run)**

1. Pre-shapes the mixture at −23 LUFS (`audio_utils.loudness_normalize`) and caches `artifacts/intermediates/*__pre_loudnorm.wav`.
2. Runs `htdemucs_ft` + `mdx_extra_q` (`separation_two_stems=vocals`) on CUDA, max-fuses their ratio masks, and saves cached stems (`artifacts/separated/*`).
3. Applies DNS64 denoiser at 35 % wet + β=1.5 Wiener mask derived from the accompaniment, then EQs (70 Hz HPF, 12 kHz shelf) and loudness normalizes to −16 LUFS / −1 dBTP.
4. Generates AB snippets plus full-mix evals (Whisper WER 5.9 %, STOI 0.996, SI-SDR 9.36 dB) recorded in `artifacts/eval/metrics.{json,csv}`.

**Hardware + framework snapshot** (`env.txt`, `lscpu`, `nvidia-smi`)

| Resource | Detail |
|----------|--------|
| CPU | AMD EPYC 7R13 (4 vCPU, 2 cores × 2 threads, hypervisor KVM) |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU · 6 GB VRAM · driver 560.94 · CUDA 12.6 |
| Framework | Python 3.10.12 · `torch 2.5.1+cu121` (`cuda_available=True`) |

**Device utilization (metadata log)**

| Stage | Used VRAM | Free VRAM | Notes |
|-------|-----------|-----------|-------|
| after_preprocess | 5.6 GB | 16.9 GB | `artifacts/text_batched_generated__metadata.json`, GPU mem_get_info snapshot |
| after_separation | 5.6 GB | 16.9 GB | Separation ran entirely on CUDA (`device=auto→cuda`) |
| after_enhancement | 5.6 GB | 16.9 GB | DNS64 denoiser stayed within same footprint |
| after_postprocess | 5.6 GB | 16.9 GB | LUFS, EQ, snippet generation performed on GPU-enabled session |

**Timing notes**

- Audio program length is 79.33 s; Whisper VAD trims to 76.82 s after silences, so AB snippets cover every voiced chunk.
- The heavy Colab run (`run.sh` with 100 shifts) clocks ≈45 min on an A100 (see *Colab Heavy Run* table); local dual-model runs mirror that order of magnitude on 24 GB-class GPUs.
- `config/fast_center_pipeline.yaml` keeps everything on CPU/STFT and renders a 60 s clip in ≈9 s (use `bash run_fast.sh` when GPU access is limited).

**Pilot metrics (`text_batched_generated.wav`):**
- Masked music-to-speech: −32.7 dB
- STOI vs fused vocals: 0.996
- SI-SDR vs fused vocals: 9.36 dB
- WER (orig → clean): 5.9 %

| Metric | Original | Cleaned |
|--------|----------|---------|
| LUFS | −26.0 | −16.3 |
| Music ↦ Speech energy | 0 dB | −32.7 dB |
| STOI | — | 0.996 |
| SI-SDR | — | 9.36 dB |
| WER | Reference | 5.9 % |

<table>
  <thead>
    <tr>
      <th style="text-align:left">File</th>
      <th style="text-align:center">Music ↦ Speech (dB)</th>
      <th style="text-align:center">STOI</th>
      <th style="text-align:center">SI-SDR (dB)</th>
      <th style="text-align:center">WER</th>
      <th style="text-align:left">Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>text_batched_generated.wav</code></td>
      <td style="text-align:center">−32.7</td>
      <td style="text-align:center">0.996</td>
      <td style="text-align:center">9.36</td>
      <td style="text-align:center">5.9 %</td>
      <td>Pilot reference – demonstrates current best pipeline.</td>
    </tr>
    <tr>
      <td><em>Batch items</em></td>
      <td style="text-align:center">TBD</td>
      <td style="text-align:center">TBD</td>
      <td style="text-align:center">TBD</td>
      <td style="text-align:center">TBD</td>
      <td>Populate by running <code>scripts/evaluate.py</code> on each cleaned file.</td>
    </tr>
  </tbody>
</table>

---

#### ✅ TODO Roadmap

```mermaid
flowchart LR
  subgraph EXPERIMENTS[ ]
    direction TB
    A1(["HTDemucs variants"]):::experiment
    A2(["MDX / UVR fusion"]):::experiment
    A3(["Post-mask research"]):::experiment
    A1 --> A2 --> A3
  end

  subgraph AUTOMATION[ ]
    direction TB
    B1(["Batch metrics job"]):::auto
    B2(["WER guardrail CI"]):::auto
    B3(["Release scorecard"]):::auto
    B1 --> B2 --> B3
  end

  subgraph DELIVERY[ ]
    direction TB
    C1(["Stakeholder microsite"]):::delivery
    C2(["Pages audio gallery"]):::delivery
    C3(["One-click ZIP publish"]):::delivery
    C1 --> C2 --> C3
  end

  EXPERIMENTS --> AUTOMATION --> DELIVERY

  classDef experiment fill:#8ecae6,stroke:#023047,color:#072b3d,stroke-width:2px;
  classDef auto fill:#ffb703,stroke:#bb3e03,color:#023047,stroke-width:2px;
  classDef delivery fill:#219ebc,stroke:#023047,color:#e0fbfc,stroke-width:2px;
```

| Status | Task |
|--------|------|
| ⬜ | Evaluate MDX-UVR HQ3 + SoftMasking vs current fusion. |
| ⬜ | Build a GitHub Action that recomputes LUFS/STOI/WER for every PR. |
| ⬜ | Add `artifacts/eval/batch_metrics.csv` by running `evaluate.py` on each cleaned file. |
| ⬜ | Publish a GitHub Pages microsite hosting the gabalpha players for stakeholder review.
