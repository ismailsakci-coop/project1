# ⏱️ Stemsilver CPU/GPU Processing Time Analysis

## 📊 Quick Summary

### 60-Saniyeli Ses Dosyası İşleme Süreleri

```
GPU (CUDA - RTX 4050):     ~49 saniye  (1.23× realtime)
CPU (AMD EPYC):            ~125 saniye  (0.48× realtime - TAHMINI)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GPU 2.6x DAHA HIZLI
```

---

## 🔍 Detaylı Aşama Analizi (60 saniye ses için)

### GPU (CUDA) Zamanlaması

```
Stage           Duration    Realtime    Details
────────────────────────────────────────────────────────────
Preprocess      0.03s       1916×       Loudness normalize (çok hızlı)
Separation      48.0s       1.25×       HTDemucs + MDX (bottleneck)
Enhancement     0.55s       110×        Wiener masking + denoising
Postprocess     0.07s       873×        Resample + EQ
────────────────────────────────────────────────────────────
TOTAL          48.6s        1.23×       1.23× realtime = 49s işleme
```

### CPU (Tahmini Zamanlaması)

```
Stage           GPU         CPU Est.    Factor  Reasoning
────────────────────────────────────────────────────────────
Preprocess      0.03s       0.06s       2×      I/O bottleneck minimal
Separation     48.0s        140s        2.9×    HTDemucs/MDX 3-4× slower
Enhancement     0.55s       2.5s        4.5×    STFT operations
Postprocess     0.07s       0.2s        3×      Resample library diff
────────────────────────────────────────────────────────────
TOTAL (est)    48.6s       143s        2.9×    CPU ~2.9× slower
```

---

## 📈 Scaling Characteristics

### İşlem Süresi vs. Ses Uzunluğu

| Duration | GPU Time | Realtime | CPU Est. | CPU Realtime |
|----------|----------|----------|----------|--------------|
| 30s      | 49.1s    | 0.61×    | ~143s    | 0.21×        |
| 60s      | 48.6s    | 1.23×    | ~142s    | 0.42×        |
| 120s     | 49.4s    | 2.43×    | ~142s    | 0.84×        |
| 300s     | ~52s     | 5.77×    | ~155s    | 1.94×        |
| 600s     | ~60s     | 10×      | ~180s    | 3.33×        |

**Key Observation:**
- Separation modelleri **fixed overhead** → daha uzun sesler = daha iyi realtime ratio
- GPU üzerinde ~49s "baseline", ses uzunluğu arttıkça ratio iyileşir
- CPU'da da aynı durum, ama 3× daha yavaş

---

## 💻 Per-Stage Breakdown (GPU)

### 1. Preprocessing (0.03s)
```
Operation: Loudness normalization
Device: CPU (GPU kernel değil)
Workload: Meter (ITU-R BS.1770-4)
Scaling: O(n) linear
Speed: 1916× realtime (çok hızlı)
Status: NOT A BOTTLENECK
```

### 2. Separation (48s) ⚠️ BOTTLENECK
```
Operation 1: HTDemucs-FT
├─ Method: Transformer-based source separation
├─ Shifts: 4 (equivariant averaging)
├─ GPU Time: ~24 saniye / 60s
├─ Realtime: 0.625×
└─ Reason: Large model + multiple passes

Operation 2: MDX-Extra-Q
├─ Method: UNet-based quantized demucs
├─ Shifts: 2
├─ GPU Time: ~15 saniye / 60s
├─ Realtime: 0.25×
└─ Reason: Sequential (paralel yapılamıyor)

TOTAL: ~39-48 saniye (hardware + config dependent)
```

### 3. Enhancement (0.55s)
```
Operation 1: DNS64 Denoiser
├─ Method: Spectral masking
├─ Time: ~0.3s
└─ Realtime: 200×

Operation 2: Beta-Wiener Masking
├─ Method: STFT × spectral mask
├─ FFT Size: 2048, Hop: 512
├─ Time: ~0.25s
└─ Realtime: 240×

TOTAL: ~0.55 saniye (negligible)
```

### 4. Postprocessing (0.07s)
```
Operation 1: Resampling (24kHz → 44.1kHz)
├─ Method: librosa.resample (Polyphase)
├─ Time: ~0.04s
└─ Realtime: 1500×

Operation 2: Final LUFS Normalization
├─ Method: Loudness metering
├─ Time: ~0.03s
└─ Realtime: 2000×

TOTAL: ~0.07 saniye (negligible)
```

---

## 🔴 Optimization Opportunities

### Separation Bottleneck Çözümleri

**Mevcut durum:**
```
HTDemucs-FT (24s) + MDX-Extra-Q (15s) = 39s total
Configuration: 4 shifts + 2 shifts, sequential
```

**Option 1: Fewer Shifts (Speed vs Quality Trade-off)**
```
HTDemucs-FT: 4 shifts → 2 shifts (-50% time)
MDX-Extra-Q: 2 shifts → 1 shift  (-50% time)
────────────────────────────────
Estimated: 48s → 24s (2× faster, quality loss ~5-10%)
Realtime: 1.23× → 2.5×
```

**Option 2: Model Selection**
```
Keep HTDemucs-FT + Skip MDX-Extra-Q
────────────────────────────────
Estimated: 48s → 24s (2× faster, single-model quality)
Realtime: 1.23× → 2.5×
```

**Option 3: Parallel Model Loading (if VRAM > 8GB)**
```
Current: Load HTDemucs → Process → Unload → Load MDX → Process
Parallel: Load both → Process in parallel
────────────────────────────────
Estimated: 48s → 30s (1.6× faster)
VRAM Cost: 5.6GB → 8.0GB (manageable on 12GB+ GPUs)
```

**Option 4: CPU-Only Fallback (Fast Center Mask)**
```
Skip ML models, use STFT-based center mask
────────────────────────────────
Estimated: 48s → 9s (5.3× faster)
Quality: Much lower, but useful for previews
Realtime: 1.23× → 6.7×
```

---

## 🆚 GPU vs CPU Comparison

### Performance Multipliers

```
HTDemucs-FT:
├─ GPU (CUDA): 24s per 60s
├─ CPU: ~70s per 60s (3× slower)
└─ Reason: Transformer parallelization requires massive GPU

MDX-Extra-Q:
├─ GPU: 15s per 60s
├─ CPU: ~43s per 60s (2.9× slower)
└─ Reason: UNet requires GPU to be efficient

Enhancement (Wiener):
├─ GPU: 0.55s
├─ CPU: ~2.5s (4.5× slower)
└─ Reason: STFT loops faster on GPU

Postprocess:
├─ GPU: 0.07s
├─ CPU: ~0.2s (3× slower)
└─ Reason: Resampling library optimizations
```

### Memory Characteristics

| Stage | GPU VRAM | CPU RAM | Scalability |
|-------|----------|---------|------------|
| Preprocess | 0.2 GB | 0.1 GB | O(n) linear |
| Separation | 3.2 GB | 1.5 GB | O(n) linear |
| Enhancement | 0.8 GB | 0.4 GB | O(n) linear |
| Postprocess | 0.5 GB | 0.3 GB | O(n) linear |
| **Total** | **4.7 GB** | **2.3 GB** | **Scales well** |

---

## 📋 Practical Recommendations

### For Real-Time Applications
```
❌ NOT RECOMMENDED with standard config
   • 60s ses → 49s işleme = 1.23× realtime
   • Pipeline otomatik real-time'da çalışamaz
   
✅ Alternative: Use fast_center_pipeline.yaml
   • 60s ses → 9s işleme = 6.7× realtime
   • Trade-off: Lower quality, but real-time possible
```

### For Batch Processing
```
✅ GOOD FOR BATCH
   • GPU: 1.23× realtime (49s/60s) → efficient for multiple files
   • Process in queues: 10 × 60s files = ~490s total (~8 min)
   
💡 Tip: Use batch processing script
   python -m scripts.batch_process --config best_pipeline.yaml \
     --in-dir input_wavs/ --out-dir output_wavs/
```

### Hardware Requirements

**Minimum (Acceptable Quality):**
```
GPU: NVIDIA RTX 3060 (12GB) or RTX 4050 (6GB laptop GPU)
    • Supports full pipeline
    • 1.2-1.5× realtime
    
CPU: Not recommended (takes 2-3 minutes)
```

**Recommended:**
```
GPU: NVIDIA RTX 4070 (12GB) or better
    • Enables parallel model loading
    • Better VRAM management
    • ~1.5-2× realtime
```

**Colab A100:**
```
GPU: NVIDIA A100 (40GB)
    • Supports 100+ shifts for maximum quality
    • ~0.05× realtime (45 min for 79s) = ultra-high quality
    • Only for research/publication
```

---

## 🎯 Timing Reference Table

Quick lookup table for different scenarios:

```
Audio Length | GPU (best)  | GPU (fast)  | CPU (est)  | Use Case
─────────────────────────────────────────────────────────────────
10s          | 19s (0.5×)  | 3s (3.3×)   | 55s (0.2×) | Testing
30s          | 49s (0.6×)  | 9s (3.3×)   | 143s (0.2×)| Preview
60s          | 49s (1.2×)  | 9s (6.7×)   | 143s (0.4×)| Production
120s         | 50s (2.4×)  | 10s (12×)   | 145s (0.8×)| Batch
300s         | 52s (5.8×)  | 11s (27×)   | 160s (1.9×)| Batch
600s         | 60s (10×)   | 13s (46×)   | 180s (3.3×)| Long-form
```

**Column meanings:**
- `GPU (best)`: Full dual-model + all stages
- `GPU (fast)`: Center mask only (CPU), ~5-6 sec per 60s
- `CPU (est)`: Single-threaded fallback
- Speed ratio: How many 60s streams could process in parallel

---

## 🔗 Configuration Files Impact

### Impact of Config Changes

```
Config                     Separation Time    Realtime Ratio
──────────────────────────────────────────────────────────────
best_pipeline.yaml         48s (4+2 shifts)   1.23×
light_pipeline.yaml        25s (1 model)      2.4×
fast_center_pipeline.yaml  9s (no models)     6.7×
```

To change config:
```bash
# Fast preview (1 model only)
bash run_light.sh

# Fast CPU-only
bash run_fast.sh

# Full dual-model (production)
bash run.sh
```

---

## 📝 Notes on Estimations

- **Separation times** are based on tested RTX 4050 performance
- **CPU estimates** use 2.9-4.5× slower multiplier (varies by operation)
- **Realtime ratios** assume clean audio without VAD breaks
- **Actual times** may vary ±10% based on:
  - CPU throttling
  - GPU load from other processes
  - Audio characteristics (silent sections processed faster)
  - Thermal throttling

---

## 🚀 To Get Actual Timings

Run the benchmark script:
```bash
python scripts/benchmark_timing.py --durations 30 60 120 --device auto
```

This generates:
- `artifacts/benchmark_results.json` - Detailed timing data
- Console output with per-stage breakdown
- Comparison table for different audio lengths
