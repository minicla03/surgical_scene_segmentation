# Inference Latency Evaluation

How the inference latency and FPS of the baseline models were measured, and what was obtained.

## 1. Goal

Measure the **end-to-end** time needed to turn one video frame into a segmentation label map, as in frame-by-frame
online use: batch size 1, including pre-processing and post-processing, not only the network forward pass.

## 2. Models

| Model | Weights used in this run | Python environment |
|---|---|---|
| U-Net | DSAD, seed 42, learning rate 1e-3, best checkpoint | Main environment |
| U-Mamba | DSAD, seed 42, learning rate 1e-3, best checkpoint | Dedicated U-Mamba environment |
| Mask2Former pretrained (ADE20k) | DSAD, seed 42, learning rate 1e-3, best checkpoint | Main environment |

- Mask2Former trained from scratch is not part of the benchmark.
- The script takes the first best-checkpoint file it finds in the model's checkpoint folder (alphabetical order of the paths). The learning rate was therefore **not** chosen on performance. Weight values are not expected to affect latency materially.

## 3. Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA L40S (46,068 MiB), one GPU for all models |
| Node | `bimbogigi` |
| Driver | 615.71.09 |
| CPU allocation | 8 cores, 8 PyTorch threads |
| Host memory requested | 64 GB |
| CUDA / cuDNN | 11.8 / 8.7.0 |

| Library | Main environment | U-Mamba environment |
|---|---|---|
| Python | 3.11.15 | 3.10.22 |
| PyTorch | 2.1.2 | 2.0.1 |
| MONAI | 1.3.0 | 1.3.0 |
| Transformers | 4.40.2 | 4.36.2 |
| mamba-ssm | not used | 1.2.0.post1 |
| causal-conv1d | not used | 1.2.0.post2 |

U-Mamba needs its own software stack, so the benchmark runs as **two consecutive processes in the same job, on the same GPU**: first U-Net and Mask2Former, then U-Mamba. Both append to the same result files.

The GPU showed no other process at the start of the job. The node was not reserved exclusively.

## 4. Measurement settings

| Setting | Value |
|---|---|
| Batch size | 1 |
| Network input (H × W) | 384 × 672 for every model |
| Native frame size (DSAD) | 1024 × 1280 |
| Precision | FP16 autocast |
| Inference mode | `model.eval()`, `torch.inference_mode()` |
| cuDNN benchmark mode | Enabled |
| Frames | 100, evenly spaced over the whole dataset, reused cyclically |
| Warm-up iterations (discarded) | 100 |
| Timed iterations | 1,000 |
| Seed | 42 |

The input size is deliberately the same for all models and datasets. It overrides each dataset's training resolution, so for DSAD it **differs from the 384 × 480 used for training and for the accuracy metrics**. Latency and accuracy figures for DSAD therefore do not refer to the same input size.

Frames are decoded once and kept in host memory before timing starts, so disk access and image decoding are excluded.

## 5. What is timed

For each frame, the timed pipeline is:

| Stage | Operations |
|---|---|
| **Pre-processing** | Copy of the RGB 8-bit frame from host to GPU; conversion to float; bilinear resize to 384 × 672; division by 255; ImageNet mean/std normalisation (pretrained Mask2Former only) |
| **Forward** | Network inference. For Mask2Former, only the Hugging Face model, up to query class and mask logits |
| **Post-processing** | For Mask2Former, conversion of query outputs to per-class score maps and upsampling to input size. For all models: arg-max, nearest-neighbour upsampling to native frame size, conversion to 8-bit, copy back to host |

No padding is needed at this input size.

Pre-processing runs on the GPU, whereas training and evaluation use CPU transforms. An automated test
(`test/test_benchmark_latency.py`) checks that the two give the same input tensor, within a tolerance of 1e-5.

### Timing method

- **End-to-end latency** is measured on the host with `time.perf_counter()`. The GPU is synchronised
  (`torch.cuda.synchronize()`) before starting and before stopping the clock.
- The **per-stage split** is measured with CUDA events. It is indicative only: it does not include all host-side Python overhead, so the three stages need not add up to the end-to-end figure.

### Reported quantities

- Median and 95th percentile of the end-to-end latency (mean, standard deviation, minimum and maximum are also saved).
- FPS computed as 1000 / latency: from the median latency and from the 95th-percentile latency.
- Median time of each stage.
- Number of model parameters.
- Peak GPU memory allocated by PyTorch during the timed iterations.


## 6. Limitations

- No model-specific optimisation (TorchScript, `torch.compile`, ONNX, TensorRT) was applied.
- Results are specific to the L40S and do not transfer directly to other hardware.
- Video capture, image decoding and display are not included, so full-system frame rates would be lower.

## 7. Reproducing the benchmark

Configuration: `configs/benchmark/latency.yaml`. Code: `benchmark_inference.py` and `src/benchmark/latency.py`.

```bash
cd /homes/cmininno/tesi/training_script/benchmark
sbatch benchmark_latency.sh "datasets=[dsad]"   # the run reported here
sbatch benchmark_latency.sh                     # all three datasets
```

The first command is reconstructed from the configuration saved with the results.

Outputs are written to `outputs/benchmark/latency_<jobid>/`:

| File | Content |
|---|---|
| `results.md`, `results.csv` | Summary tables |
| `results.json` | Configuration, software environment and all per-frame latencies |

They are also logged to Weights & Biases, run `latency_<jobid>`, group `latency_benchmark`.
