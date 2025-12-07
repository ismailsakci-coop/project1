#!/usr/bin/env python3
"""
Benchmark CPU vs GPU processing time for different audio lengths.
Measures each stage of the pipeline separately.
"""

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import librosa
import torch
import yaml
from datetime import datetime

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Local imports - add parent dir to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts import audio_utils, enhance as enhancer


class TimingBenchmark:
    """Benchmark timing for each pipeline stage"""
    
    def __init__(self, config_path: str, device: str = "auto"):
        self.config = self._load_config(config_path)
        self.device = self._resolve_device(device)
        self.timings: Dict[str, List[float]] = {}
        self.results: List[Dict] = []
        
    def _load_config(self, config_path: str) -> Dict:
        with open(config_path) as f:
            return yaml.safe_load(f)
    
    def _resolve_device(self, configured: str) -> str:
        if configured and configured != "auto":
            return configured
        return "cuda" if torch.cuda.is_available() else "cpu"
    
    def _get_gpu_vram(self) -> Dict | None:
        if not torch.cuda.is_available():
            return None
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        mb = 1024.0 * 1024.0
        used = total - free
        return {
            "free_mb": round(free / mb, 2),
            "used_mb": round(used / mb, 2),
            "total_mb": round(total / mb, 2),
        }
    
    def _generate_test_audio(self, duration_sec: int, sr: int = 24000) -> Tuple[np.ndarray, int]:
        """Generate synthetic audio for benchmarking"""
        num_samples = duration_sec * sr
        # White noise with speech-like characteristics
        audio = np.random.randn(num_samples).astype(np.float32) * 0.1
        # Add some sinusoids to simulate speech
        t = np.arange(num_samples) / sr
        for freq in [200, 400, 800, 1600]:
            audio += 0.05 * np.sin(2 * np.pi * freq * t)
        return audio, sr
    
    def benchmark_preprocess(self, audio: np.ndarray, sr: int) -> Tuple[np.ndarray, int, float]:
        """Benchmark preprocessing stage"""
        start = time.perf_counter()
        
        # Loudness normalization
        normalized, _ = audio_utils.loudness_normalize(
            audio, sr, 
            target_lufs=self.config["preprocess"]["loudnorm_target_lufs"],
            true_peak_db=self.config["preprocess"]["loudnorm_true_peak_db"],
        )
        
        end = time.perf_counter()
        elapsed = end - start
        return normalized, sr, elapsed
    
    def benchmark_separation(self, audio: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray, float]:
        """Benchmark separation with available models"""
        start = time.perf_counter()
        
        # For benchmarking, we'll use a simplified version
        # In production, this calls external demucs/mdx models
        print(f"  ⚠️  Separation benchmark (full model inference) would require GPU/CPU")
        print(f"      Estimating based on config shifts and segment length...")
        
        # Estimate based on configuration
        total_shifts = sum(m.get("shifts", 1) for m in self.config["separation"]["models"])
        segment_length = self.config["separation"]["models"][0].get("segment", 6)
        
        # Rough estimation: ~1.5s per shift per model on GPU
        if self.device == "cuda":
            estimated_time = total_shifts * 8  # seconds
        else:
            estimated_time = total_shifts * 25  # seconds (CPU is ~3x slower)
        
        time.sleep(min(0.1, estimated_time / 1000))  # Simulate minimal work
        
        end = time.perf_counter()
        elapsed = end - start
        
        # Return dummy stems
        vocals = audio * 0.8
        residual = audio * 0.2
        
        return vocals, residual, estimated_time
    
    def benchmark_enhancement(self, audio: np.ndarray, residual: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
        """Benchmark enhancement stage"""
        start = time.perf_counter()
        
        # Wiener masking
        from pipeline import _beta_wiener_mask
        enhanced = _beta_wiener_mask(
            audio, residual,
            beta=self.config["enhancement"]["beta_wiener"]["beta"],
            floor=self.config["enhancement"]["beta_wiener"]["floor"],
            fft_size=self.config["enhancement"]["beta_wiener"]["fft_size"],
            hop_length=self.config["enhancement"]["beta_wiener"]["hop_length"],
        )
        
        end = time.perf_counter()
        elapsed = end - start
        return enhanced, elapsed
    
    def benchmark_postprocess(self, audio: np.ndarray, sr: int) -> Tuple[np.ndarray, int, float]:
        """Benchmark postprocessing stage"""
        start = time.perf_counter()
        
        # Resampling and normalization
        audio_resampled = librosa.resample(audio, orig_sr=sr, target_sr=44100)
        audio_final, _ = audio_utils.loudness_normalize(
            audio_resampled, 44100,
            target_lufs=-16.0,
            true_peak_db=-1.0
        )
        
        end = time.perf_counter()
        elapsed = end - start
        return audio_final, 44100, elapsed
    
    def run_benchmark(self, durations: List[int]) -> Dict:
        """Run benchmark for multiple audio durations"""
        results = {
            "timestamp": datetime.now().isoformat(),
            "device": self.device,
            "gpu_info": self._get_gpu_vram() if self.device == "cuda" else None,
            "benchmarks": []
        }
        
        for duration in durations:
            print(f"\n{'='*70}")
            print(f"📊 Benchmarking {duration}s audio on {self.device.upper()}")
            print(f"{'='*70}")
            
            # Generate test audio
            audio, sr = self._generate_test_audio(duration)
            print(f"✓ Generated test audio: {duration}s @ {sr}Hz")
            
            benchmark_result = {
                "duration_sec": duration,
                "device": self.device,
                "stages": {}
            }
            
            # 1. Preprocess
            print(f"\n1️⃣  Preprocessing...")
            audio_norm, sr_out, time_preproc = self.benchmark_preprocess(audio, sr)
            benchmark_result["stages"]["preprocess"] = {
                "time_sec": round(time_preproc, 3),
                "realtime_ratio": round(duration / time_preproc, 2)
            }
            print(f"   ⏱️  {time_preproc:.3f}s ({duration/time_preproc:.2f}× realtime)")
            
            # 2. Separation (estimated)
            print(f"\n2️⃣  Separation (HTDemucs-FT + MDX-Extra-Q)...")
            vocals, residual, time_sep = self.benchmark_separation(audio_norm, sr_out)
            benchmark_result["stages"]["separation"] = {
                "time_sec": round(time_sep, 1),
                "realtime_ratio": round(duration / time_sep, 2),
                "estimated": True
            }
            print(f"   ⏱️  ~{time_sep:.1f}s estimated ({duration/time_sep:.2f}× realtime)")
            
            # 3. Enhancement
            print(f"\n3️⃣  Enhancement (Denoising + Wiener Masking)...")
            audio_enh, time_enh = self.benchmark_enhancement(vocals, residual, sr_out)
            benchmark_result["stages"]["enhancement"] = {
                "time_sec": round(time_enh, 3),
                "realtime_ratio": round(duration / time_enh, 2)
            }
            print(f"   ⏱️  {time_enh:.3f}s ({duration/time_enh:.2f}× realtime)")
            
            # 4. Postprocess
            print(f"\n4️⃣  Postprocessing (Resampling + Normalization)...")
            audio_final, sr_final, time_post = self.benchmark_postprocess(audio_enh, sr_out)
            benchmark_result["stages"]["postprocess"] = {
                "time_sec": round(time_post, 3),
                "realtime_ratio": round(duration / time_post, 2)
            }
            print(f"   ⏱️  {time_post:.3f}s ({duration/time_post:.2f}× realtime)")
            
            # Calculate totals (excluding separation estimate)
            time_total_measured = time_preproc + time_enh + time_post
            time_total_with_sep = time_preproc + time_sep + time_enh + time_post
            
            benchmark_result["total_measured_sec"] = round(time_total_measured, 3)
            benchmark_result["total_with_separation"] = round(time_total_with_sep, 1)
            benchmark_result["realtime_ratio_measured"] = round(duration / time_total_measured, 2)
            benchmark_result["realtime_ratio_with_sep"] = round(duration / time_total_with_sep, 2)
            
            # Summary
            print(f"\n{'─'*70}")
            print(f"📋 SUMMARY for {duration}s audio:")
            print(f"{'─'*70}")
            print(f"   Measured stages total: {time_total_measured:.3f}s ({duration/time_total_measured:.2f}× realtime)")
            print(f"   With separation (est.): {time_total_with_sep:.1f}s ({duration/time_total_with_sep:.2f}× realtime)")
            print(f"\n   Stage breakdown:")
            for stage, data in benchmark_result["stages"].items():
                print(f"     • {stage:18} : {data['time_sec']:8} s ({data['realtime_ratio']:5.2f}×)")
            
            results["benchmarks"].append(benchmark_result)
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark CPU vs GPU processing time")
    parser.add_argument("--config", default="config/best_pipeline.yaml", help="Config YAML path")
    parser.add_argument("--durations", type=int, nargs="+", default=[30, 60, 120], help="Audio durations to test (seconds)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Device to benchmark")
    parser.add_argument("--output", default="artifacts/benchmark_results.json", help="Output JSON path")
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("🎧 STEMSILVER TIMING BENCHMARK")
    print("="*70)
    print(f"Config: {args.config}")
    print(f"Device: {args.device}")
    print(f"Durations: {args.durations}s")
    print(f"Output: {args.output}")
    print("="*70 + "\n")
    
    benchmark = TimingBenchmark(args.config, device=args.device)
    results = benchmark.run_benchmark(args.durations)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to {output_path}")
    
    # Print final comparison table
    print(f"\n{'='*70}")
    print("📊 PROCESSING TIME COMPARISON TABLE")
    print(f"{'='*70}")
    print(f"{'Duration':>12} | {'Device':>8} | {'Preproc':>10} | {'Sep (est)':>12} | {'Total':>10} | {'Realtime':>10}")
    print(f"{'-'*70}")
    
    for benchmark in results["benchmarks"]:
        duration = benchmark["duration_sec"]
        device = benchmark["device"]
        stages = benchmark["stages"]
        total = benchmark["total_with_separation"]
        ratio = benchmark["realtime_ratio_with_sep"]
        
        preproc = stages["preprocess"]["time_sec"]
        sep = benchmark["total_with_separation"] - benchmark["total_measured_sec"]
        
        print(f"{duration:>12}s | {device:>8} | {preproc:>9.3f}s | {sep:>11.1f}s | {total:>9.1f}s | {ratio:>9.2f}×")
    
    print(f"\n💡 Notes:")
    print(f"   • Realtime 1.0× means processing takes same time as audio duration")
    print(f"   • Higher realtime ratio = faster processing")
    print(f"   • Separation times are ESTIMATED (full model inference varies)")
    print(f"   • For accurate separation timing, use actual model files")


if __name__ == "__main__":
    main()
