# Inference Latency Evaluation

How the inference latency and FPS of the baseline models were measured, and what was obtained.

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
