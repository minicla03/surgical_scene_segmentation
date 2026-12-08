| Model | Latency median (ms) | Latency p95 (ms) | FPS (median) | FPS (p95) | Params (M) | Env | GPU / host |
|---|---:|---:|---:|---:|---:|---|---|
| U-Net | 3.56 | 3.96 | 280.7 | 252.3 | 6.50 | tesi_venv | NVIDIA L40S / dracula |
| U-Mamba | 4.75 | 7.50 | 210.5 | 133.3 | 15.06 | umamba | NVIDIA L40S / dracula |
| Mask2Former-Swin-B | 46.71 | 48.05 | 21.4 | 20.8 | 106.89 | tesi_venv | NVIDIA L40S / dracula |
| Mask2Former-R50 | 22.40 | 22.66 | 44.6 | 44.1 | 44.01 | tesi_venv | NVIDIA L40S / dracula |
| INSID3 DINOv3-L per-class N=1 bilinear | 348.19 | 369.65 | 2.9 | 2.7 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L per-class N=1 crf | 845.39 | 1099.44 | 1.2 | 0.9 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L per-class N=4 bilinear | 359.00 | 379.66 | 2.8 | 2.6 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L per-class N=4 crf | 865.10 | 1059.66 | 1.2 | 0.9 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L per-class N=16 bilinear | 423.00 | 562.33 | 2.4 | 1.8 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L per-class N=16 crf | 931.14 | 1166.02 | 1.1 | 0.9 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L frame-budget N=1 bilinear | 340.17 | 385.56 | 2.9 | 2.6 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L frame-budget N=1 crf | 720.70 | 931.73 | 1.4 | 1.1 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L frame-budget N=4 bilinear | 345.31 | 363.06 | 2.9 | 2.8 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L frame-budget N=4 crf | 718.92 | 919.28 | 1.4 | 1.1 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L frame-budget N=16 bilinear | 359.54 | 511.09 | 2.8 | 2.0 | 303.15 | insid3 | NVIDIA L40S / dracula |
| INSID3 DINOv3-L frame-budget N=16 crf | 864.37 | 1091.32 | 1.2 | 0.9 | 303.15 | insid3 | NVIDIA L40S / dracula |
| Linear probe DINOv3-L per-class (N=4) | 54.71 | 62.74 | 18.3 | 15.9 | 303.15 | insid3 | NVIDIA L40S / dracula |
| Linear probe DINOv3-L frame-budget (N=4) | 51.93 | 58.93 | 19.3 | 17.0 | 303.15 | insid3 | NVIDIA L40S / dracula |
