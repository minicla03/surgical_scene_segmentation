# Inference Latency Evaluation

How the inference latency and FPS of the baseline models and of INSID3 (with the linear-probe control and the
encoder study) were measured, and what was obtained. Sections 1-8 cover the baselines, section 9 INSID3.

## 1. Goal

Measure the **end-to-end** time needed to turn one video frame into a segmentation label map, as in frame-by-frame
online use: batch size 1, including pre-processing and post-processing, not only the network forward pass.

## 2. Models

| Model | Configuration | Python environment |
|---|---|---|
| U-Net | `baseline/unet` | Main environment (`tesi_venv`) |
| U-Mamba | `baseline/u_mamba` | Dedicated U-Mamba environment (`umamba`) |
| Mask2Former Swin-B | `baseline/mask2former`, with the input normalisation of the pretrained model | Main environment |
| Mask2Former R50 | `baseline/mask2former_r50`, bicubic resize as in its training (de Jong recipe) | Main environment |

The benchmark is **independent of datasets and checkpoints**: only the architecture is built (13 output classes) and
no weights are loaded. Latency does not depend on the weight values or on the pixel values of the frames.

## 3. Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA L40S (46,068 MiB, compute capability 8.9), one GPU for all models |
| Node | `bimbogigi` |
| Driver | 615.71.09 |
| CPU allocation | 4 cores, 4 PyTorch threads |
| CUDA / cuDNN | 11.8 / 8.7.0 |
| Slurm job | 229895 |

| Library | Main environment | U-Mamba environment |
|---|---|---|
| Python | 3.11.15 | 3.10.22 |
| PyTorch | 2.1.2 | 2.0.1 |
| MONAI | 1.3.0 | 1.3.0 |
| Transformers | 4.40.2 | 4.36.2 |
| mamba-ssm | not used | 1.2.0.post1 |
| causal-conv1d | not used | 1.2.0.post2 |

U-Mamba needs its own software stack, so the benchmark runs as **two consecutive processes in the same job, on the same
GPU**: first U-Net and the two Mask2Former models, then U-Mamba. Both write into the same result files; rows are
merged in configuration order. The node was not reserved exclusively.

## 4. Measurement settings

| Setting | Value |
|---|---|
| Batch size | 1 |
| Network input (H × W) | 384 × 672 for every model |
| Native frame size (H × W) | 480 × 854 (CholecSeg8k) |
| Output classes | 13 |
| Precision | FP16 autocast |
| Inference mode | `model.eval()`, `torch.inference_mode()` |
| cuDNN benchmark mode | Enabled |
| Frames | 100 synthetic random RGB 8-bit frames, generated once, kept in host memory and reused cyclically |
| Warm-up iterations (discarded) | 100 |
| Timed iterations | 1,000 |
| Seed | 42 |

The input size is deliberately the same for all models. It differs from the training resolutions (240 × 432 for
CholecSeg8k, 384 × 480 for DSAD, 512 × 512 for the de Jong recipe), so latency and accuracy figures do not refer to the
same input size. The native frame size affects only pre- and post-processing.

## 5. What is timed

For each frame, the timed pipeline is:

| Stage | Operations |
|---|---|
| **Pre-processing** | Copy of the RGB 8-bit frame from host to GPU; conversion to float; resize to 384 × 672 (bilinear; bicubic for Mask2Former R50); division by 255; ImageNet mean/std normalisation (Mask2Former only) |
| **Forward** | Network inference. For Mask2Former, only the Hugging Face model, up to query class and mask logits |
| **Post-processing** | For Mask2Former, conversion of query outputs to per-class score maps and upsampling to input size. For all models: arg-max, nearest-neighbour upsampling to native frame size, conversion to 8-bit, copy back to host |

No padding is needed at this input size.

Pre-processing runs on the GPU, whereas training and evaluation use CPU transforms. An automated test
(`test/test_benchmark_latency.py`) checks that the two give the same input tensor, within a tolerance of 1e-5.

### Timing method

- **End-to-end latency** is measured on the host with `time.perf_counter()`. The GPU is synchronised
  (`torch.cuda.synchronize()`) before starting and before stopping the clock.
- The **per-stage split** is measured with CUDA events. It is indicative only: it does not include all host-side Python
  overhead, so the three stages need not add up to the end-to-end figure.

### Reported quantities

- Median and 95th percentile of the end-to-end latency (mean, standard deviation, minimum and maximum are also saved).
- FPS computed as 1000 / latency: from the median latency and from the 95th-percentile latency.
- Median time of each stage.
- Number of model parameters.
- Peak GPU memory allocated by PyTorch during the timed iterations.

## 6. Results

From [docs/benchmark/results.md](benchmark/results.md) and `results.csv` (1,000 timed iterations per model).

| Model | Params (M) | Latency median (ms) | Latency p95 (ms) | FPS (median) | FPS (p95) | Pre / forward / post median (ms) | Peak GPU memory (MB) |
|---|---:|---:|---:|---:|---:|---|---:|
| U-Net | 6.50 | 2.29 | 2.58 | 436.8 | 387.6 | 0.22 / 1.95 / 0.10 | 82 |
| U-Mamba | 15.06 | 4.81 | 7.41 | 207.8 | 135.0 | 0.22 / 4.47 / 0.10 | 303 |
| Mask2Former Swin-B | 106.89 | 46.91 | 49.18 | 21.3 | 20.3 | 0.25 / 46.20 / 0.32 | 882 |
| Mask2Former R50 | 44.01 | 22.69 | 23.64 | 44.1 | 42.3 | 0.24 / 22.13 / 0.25 | 522 |

- All models exceed the 25 FPS of typical laparoscopic video except Mask2Former Swin-B (21.3 FPS median).
- The forward pass dominates in every model; pre- and post-processing take well under 1 ms.
- U-Mamba has a wider latency spread (p95 / median ≈ 1.5) than the other models (≈ 1.04–1.13).

## 7. Limitations

- No model-specific optimisation (TorchScript, `torch.compile`, ONNX, TensorRT) was applied.
- Results are specific to the L40S and do not transfer directly to other hardware.
- U-Mamba runs with different PyTorch and Transformers versions.
- Video capture, image decoding and display are not included, so full-system frame rates would be lower.

## 8. Reproducing the benchmark

Configuration: `configs/benchmark/latency.yaml` (OmegaConf, overridable from the command line, e.g.
`n_iters=200 native_size=[1024,1280]`). Code: `benchmark_inference.py` and `src/benchmark/latency.py`.

```bash
cd /homes/cmininno/tesi/training_script/benchmark
sbatch benchmark_latency.sh                                   # full benchmark
sbatch benchmark_latency.sh n_iters=200                       # OmegaConf overrides (both phases)
WANDB=0 sbatch benchmark_latency.sh                           # no W&B
TESI_MODELS=unet,mask2former_swin sbatch benchmark_latency.sh # subset of the main-environment models
```

The job runs `models_only=[unet,mask2former_swin,mask2former_r50] env_tag=tesi_venv` and then
`models_only=[u_mamba] env_tag=umamba` with the same `run_dir` (`RUN_DIR` in the script, `latency_<jobid>`).

| File | Content |
|---|---|
| `results.md`, `results.csv` | Summary tables |
| `results.json` | Configuration, software environments and all per-frame latencies |

The results reported here are in [docs/benchmark/](benchmark/). They are also logged to Weights & Biases (one run per
job, `latency_<jobid>`, group `latency_benchmark`, updated after every model); `benchmark_to_wandb.py` re-uploads a
finished `run_dir` when the upload failed.

## 9. INSID3 and the encoder study

### 9.1 Jobs

| Job | Node | What | Results |
|---|---|---|---|
| 251840 | `dracula` | Baselines again (same protocol as sections 4-5) + INSID3 DINOv3-L, official build, all operating points | [latency_251840/](benchmark/latency_251840/) |
| 253014 | `mereu` | Encoder study: 8 encoders at one operating point | [latency_253014/](benchmark/latency_253014/) |

Job 251840 reruns the baselines so that they and INSID3 come from the same job, node and GPU. Its baseline figures
(e.g. U-Net 3.56 ms median) differ from section 6 (job 229895, node `bimbogigi`, 2.29 ms) because of the node; the
thesis tables use job 251840 for every model.

### 9.2 Differences from the baseline benchmark

INSID3's cost depends on the content (the number of clusters of each target frame), so random frames and random
weights cannot be used.

| Setting | Value |
|---|---|
| Weights | Real (official DINOv3-L; study encoders as in `src/insid3/encoders.py`) |
| Frames | 100 real CholecSeg8k fold-0 test frames, spread evenly over the sorted test ids, loaded in RAM (decoding not timed) |
| Warm-up / timed iterations | 10 / 200 (two passes over the frames) |
| Input | 1024 × 1024 (paper default), native size 480 × 854 |
| Precision | Official: BF16 autocast in the encoder, FP32 elsewhere; cuDNN benchmark off as in the accuracy runs |
| Hyperparameters | Paper defaults (`tau` 0.6, `alpha` 0.2); for the study encoders `s` = 0.488 × basis columns (500/1024 for DINOv3-L) |
| References | Encoded once before timing (setup, reported apart); probe fitted before timing |
| Correctness check | Before timing, each pipeline's label map is compared with `Runner.process_target` (accuracy code) on 3 frames: 100% identical pixels in both jobs |
| Timing | `time.perf_counter()` with `torch.cuda.synchronize()` at every stage boundary (part of the pipeline runs on the CPU) |
| Environment | `insid3` (Python 3.10, PyTorch 2.14.1 + CUDA 12.6, scikit-learn 1.7.2), 4 CPU cores |

Stages: `pre` (host-to-GPU, resize, normalisation), `encode` (DINOv3 forward, L2 normalisation, positional
debiasing), `cluster` (agglomerative clustering of the target patches, sklearn on the CPU, and cluster prototypes),
`match` (similarity with the references and scoring), `refine` (upsampling to native size: bilinear or CRF),
`compose` (multi-class composition, label map to the host). Linear probe: `pre`, `encode` (no debiasing), `match`
(probe logits upsampled), `compose`. Each stage is a median on its own, so the stages do not add up to the median
end-to-end latency. In the baseline-style split, forward = `encode` and post = everything after it.

Code: `benchmark_insid3.py`, `src/benchmark/insid3_latency.py`, `configs/benchmark/latency_insid3.yaml`,
`scripts/insid3/benchmark_latency.sh`, `test/test_insid3_latency.py`.

### 9.3 Results: INSID3 DINOv3-L (job 251840)

Median ms. One-shot = frame-budget N=1 (one reference image), the paper's protocol.

| Configuration | Median | p95 | FPS (median) | pre | encode | cluster | match | refine | compose |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-shot, CRF | 720.7 | 931.7 | 1.39 | 17.0 | 35.9 | 278.1 | 12.0 | 377.4 | 0.8 |
| 1-shot, bilinear | 340.2 | 385.6 | 2.94 | 17.3 | 35.9 | 274.0 | 11.9 | 0.3 | 0.9 |
| per-class N=4, bilinear | 359.0 | 379.7 | 2.79 | 17.1 | 36.1 | 266.1 | 38.4 | 0.3 | 1.0 |
| Linear probe, per-class N=4 | 54.7 | 62.7 | 18.28 | 15.8 | 36.4 | - | 1.4 | - | 1.1 |

All operating points (both protocols, N = 1, 4, 16, bilinear and CRF) are in
[latency_251840/results_insid3.md](benchmark/latency_251840/results_insid3.md). Peak GPU memory 12.3 GB.

- The CPU clustering (~270 ms) dominates without CRF; the CRF adds ~63 ms per queried class.
- Comparison with the paper (Appendix D, Tab. 12: 302 ms, 1 shot, 1 class, RTX 4090, FP32 = encoder + debiasing
  78 + clustering 166 + similarity 3 + CRF 55): the same components here sum to ≈ 375 ms (36 + 274 + 2.5 + 62.5, the
  last two per class, i.e. 8-class measurements divided by 8; the CRF per class is the same with 6 classes). With
  pre-processing and composition, ≈ 393 ms. Whether the paper's 302 ms includes pre-processing is not stated here.

### 9.4 Results: encoder study (job 253014)

Operating point: per-class N=4 (8 classes, 32 references), bilinear, no CRF. DINOv3-L comes from job 251840 (dedicated
run): in job 253014 its median matches (365.6 vs 359.0 ms) but its p95 (1304 ms) contains outliers of the node.

| Encoder | Params (M) | Grid | INSID3 median | p95 | encode | cluster | match | Clusters | Probe median | Probe p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DINOv3-S | 21.6 | 64×64 | 278.3 | 324.4 | 7.3 | 231.2 | 21.3 | 4 | 22.0 | 22.9 |
| DINOv3-B | 85.7 | 64×64 | 294.9 | 326.0 | 13.2 | 235.2 | 28.2 | 4 | 28.2 | 37.7 |
| DINOv3-L (251840) | 303.2 | 64×64 | 359.0 | 379.7 | 36.1 | 266.1 | 38.4 | 13 | 54.7 | 62.7 |
| SurgeNetXL-S | 21.6 | 64×64 | 301.0 | 354.0 | 7.0 | 248.2 | 29.4 | 21 | 35.8 | 36.8 |
| SurgeNetXL-B | 85.7 | 64×64 | 286.0 | 397.8 | 12.1 | 220.6 | 33.1 | 13 | 26.8 | 27.5 |
| SurgeNetXL-L | 303.2 | 64×64 | 286.5 | 305.7 | 32.3 | 189.7 | 44.1 | 31 | 48.9 | 49.8 |
| LemonFM stage 3 | 196.2 | 64×64 | 291.1 | 310.8 | 16.6 | 227.0 | 28.9 | 2 | 32.0 | 40.5 |
| LemonFM stage 4 | 196.2 | 32×32 | 162.4 | 225.9 | 18.1 | 38.0 | 87.8 | 174 | 33.4 | 42.0 |

Pre (~17 ms), refine (0.3 ms) and compose (~1 ms) are the same for every encoder. Peak GPU memory is not compared
across the two jobs: job 253014 reports 2.8 GB for DINOv3-L against 12.3 GB in job 251840, so the two do not measure
the same thing.

- With INSID3 the encoder is a small part of the cost (7-36 ms). Clustering and matching run the same code for every
  encoder but depend on its features: the clustering scales with the number of patches (LemonFM stage 4, 32×32 grid,
  1024 patches instead of 4096: 38 ms) and with the feature geometry (190-273 ms on a 64×64 grid); matching scales
  with the number of clusters and channels.
- The encoders between 278 and 301 ms are equivalent: their differences are within the run-to-run variation of a
  CPU stage on a shared node (the DINOv3-L median differs by 2% between the two jobs). The job was not repeated.
- No INSID3 configuration is real-time (best: 6.2 FPS). The linear probe stays within 40 ms (25 FPS, the Cholec80
  frame rate) at p95 with DINOv3-S, DINOv3-B, SurgeNetXL-S and SurgeNetXL-B; DINOv3-S and SurgeNetXL-B also within
  33.3 ms (30 FPS). The L encoders are not real-time even with the probe.
- LemonFM stage 3 has a median of 2 clusters per frame (almost the whole frame in one cluster): to be read together
  with its accuracy.

### 9.5 Limitations

- Same as section 7; in addition, clustering runs on the CPU, so its time depends on the host CPU and on the load of
  a shared node.
- Reference encoding and probe fitting are setup costs (once per procedure), not timed per frame; they are in
  `results_insid3.md` (setup lines) and `insid3_setup/`.
- Fitted probe weights (`insid3_setup/**/probes/`) are not versioned; their `probes_summary.json` are.
