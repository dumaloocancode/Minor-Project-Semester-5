# FastPath: CPU-Profiled Classical Road Lane Detection (H-LANE v1–v3)

**Technical Report:** *FastPath: CPU Profiling and Photometric-IPM Refinement for Classical Road Lane Detection*

## TL;DR
* **Core Bottleneck in Baseline (`H-LANE v1`):** Full-frame grayscale Canny emits **6,547.6** active ROI edge pixels per frame. This causes `HoughLinesP` voting to take **39.6%** of runtime while locking onto left shoulders and right metallic guardrails (mean width **704.8 px**, centerline jitter **29.57 px**, **66.3 FPS** on a 2-core x86_64 CPU).
* **Refined Architecture (`H-LANE v3`):** Cropping to the lower road band, applying shadow-invariant photometric masking (HLS morphological top-hat, LAB yellow isolation, Sobel-X gating), and replacing Hough voting with a compact `320×240` bird's-eye IPM warp and prior-guided 2nd-order polynomial fit cuts active foreground pixels by **57.85%**. It runs at **140.1 FPS** (**7.14 ms mean / 9.26 ms p95**, which is **2.11× faster on average** and **2.46× lower in p95 tail latency** than v1) and reduces centerline jitter by **21.1×** (to **1.40 px**).
* **Capabilities & Robustness:** Classifies solid vs. dashed boundaries from BEV vertical occupancy (**100.0%** dashed on left ego line; **99.7–100.0%** solid on straight/shadowed right line; captures the transient dashed exit merge) and maintains **0.961 IoU** under synthetic cast shadows and **0.986 IoU** under dusk darkening (γ = 2.2).

---

## Hypotheses & Experimental Verdicts

| # | Hypothesis | Test Protocol | Verdict & Evidence |
| :--- | :--- | :--- | :--- |
| **H1** | **Compute & Noise Bottleneck:** Full-frame grayscale Canny + wide-ROI Hough voting wastes CPU cycles on sky/guardrail edges and causes guardrail lock and jitter. | 891-frame 720p sequential per-stage CPU profiling (2-core x86_64, OpenCV 4.14.0) across v1, v2, and v3 + multi-resolution scaling (720p/540p/360p). | **Confirmed.** Road-band photometric masking cuts active ROI pixels by **57.85%**. Replacing Hough voting with `320×240` IPM + prior-guided polyfit speeds up 720p throughput **2.11×** (`66.3 → 140.1 FPS`), cuts p95 latency **2.46×** (`22.77 → 9.26 ms`), and reduces centerline jitter **21.1×** (`29.57 → 1.40 px`). |
| **H2** | **Shadow & Dusk Invariance via Photometric Top-Hat:** Local morphological lightness top-hat + adaptive median gating will preserve ego-lane geometry under shadows and dusk darkening without neural networks. | Controlled perturbation stress test across 90 sampled frames: Clean, Diagonal Cast Shadows (0.42×), Dusk (γ = 2.2), and Gaussian Sensor Noise (σ = 22). | **Confirmed for lighting; bounded under noise.** `H-LANE v3` maintains **0.9613 IoU** (8.7 px drift) under cast shadows and **0.9860 IoU** (3.8 px drift) under dusk (+29.1 and +34.8 IoU pts over v1). Severe sensor noise (σ = 22) degrades v3 to **0.8430 IoU** (34.7 px drift), showing that high-frequency speckle is the main classical failure mode. |
| **H3** | **Low-Cost Curve & Lane-Type Estimation:** Compact BEV polynomial fitting enables curved tracking and solid-vs.-dashed classification within tight CPU budgets. | Vertical 16-slice BEV occupancy ratio (`r_occ ≥ 0.78` → solid) evaluated across straight, exit-merge curve, and shadowed highway segments. | **Confirmed.** Left boundary classified **100.0%** dashed across all segments; right boundary classified **99.7–100.0%** solid on straight/shadowed segments while flagging the **14–19 s** dashed exit merge (**57.9%** dashed frames). |

---

## Benchmark Snapshot (720p, 891 Frames, 2-Core x86_64 CPU)

| Pipeline | Dual Rate | Mean / p95 (ms) | CPU FPS | Centerline Jitter | Cast Shadow IoU | Dusk (γ = 2.2) IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **H-LANE v1** (Canny + Hough) | 98.32% | 15.09 / 22.77 | 66.3 | 29.57 px | 0.671 | 0.638 |
| **H-LANE v2** (Photometric + EMA) | **100.00%** | 7.71 / 10.43 | 129.7 | **1.35 px** | 0.898 | 0.898 |
| **H-LANE v3** (IPM + 2nd-Order Polyfit) | 97.08% | **7.14 / 9.26** | **140.1** | 1.40 px | **0.961** | **0.986** |

---

## Reproducing the Benchmark

```bash
pip install opencv-python numpy matplotlib
python hlane_benchmark_clean.py --video test.mp4 --out .
```
