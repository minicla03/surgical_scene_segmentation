| Model | Classes | Refs | Median (ms) | p95 (ms) | FPS (median) | pre (ms) | encode (ms) | cluster (ms) | match (ms) | refine (ms) | compose (ms) | Clusters (median) | Peak GPU (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INSID3 DINOv3-L per-class N=1 bilinear | 8 | 8 | 348.2 | 369.6 | 2.87 | 17.2 | 35.7 | 274.1 | 20.0 | 0.3 | 1.1 | 13 | 12325 |
| INSID3 DINOv3-L per-class N=1 crf | 8 | 8 | 845.4 | 1099.4 | 1.18 | 17.0 | 35.8 | 273.5 | 20.3 | 499.9 | 1.0 | 13 | 12325 |
| INSID3 DINOv3-L per-class N=4 bilinear | 8 | 32 | 359.0 | 379.7 | 2.79 | 17.1 | 36.1 | 266.1 | 38.4 | 0.3 | 1.0 | 13 | 12326 |
| INSID3 DINOv3-L per-class N=4 crf | 8 | 32 | 865.1 | 1059.7 | 1.16 | 16.4 | 35.9 | 270.6 | 38.5 | 503.6 | 1.0 | 13 | 12326 |
| INSID3 DINOv3-L per-class N=16 bilinear | 8 | 103 | 423.0 | 562.3 | 2.36 | 17.0 | 37.5 | 270.1 | 97.8 | 0.3 | 1.1 | 13 | 12328 |
| INSID3 DINOv3-L per-class N=16 crf | 8 | 103 | 931.1 | 1166.0 | 1.07 | 17.0 | 35.9 | 274.1 | 98.8 | 504.5 | 1.0 | 13 | 12328 |
| INSID3 DINOv3-L frame-budget N=1 bilinear | 6 | 1 | 340.2 | 385.6 | 2.94 | 17.3 | 35.9 | 274.0 | 11.9 | 0.3 | 0.9 | 13 | 12325 |
| INSID3 DINOv3-L frame-budget N=1 crf | 6 | 1 | 720.7 | 931.7 | 1.39 | 17.0 | 35.9 | 278.1 | 12.0 | 377.4 | 0.8 | 13 | 12325 |
| INSID3 DINOv3-L frame-budget N=4 bilinear | 6 | 4 | 345.3 | 363.1 | 2.90 | 17.4 | 35.8 | 276.3 | 14.8 | 0.3 | 0.9 | 13 | 12325 |
| INSID3 DINOv3-L frame-budget N=4 crf | 6 | 4 | 718.9 | 919.3 | 1.39 | 17.0 | 35.8 | 273.7 | 15.0 | 376.1 | 0.8 | 13 | 12325 |
| INSID3 DINOv3-L frame-budget N=16 bilinear | 8 | 16 | 359.5 | 511.1 | 2.78 | 17.4 | 35.8 | 275.4 | 31.1 | 0.3 | 1.1 | 13 | 12325 |
| INSID3 DINOv3-L frame-budget N=16 crf | 8 | 16 | 864.4 | 1091.3 | 1.16 | 17.0 | 35.9 | 276.7 | 31.1 | 501.3 | 1.0 | 13 | 12325 |
| Linear probe DINOv3-L per-class (N=4) | 8 | 32 | 54.7 | 62.7 | 18.28 | 15.8 | 36.4 | 0.0 | 1.4 | 0.0 | 1.1 | nan | 11951 |
| Linear probe DINOv3-L frame-budget (N=4) | 6 | 4 | 51.9 | 58.9 | 19.26 | 15.1 | 36.4 | 0.0 | 0.3 | 0.0 | 0.2 | nan | 11951 |

Setup (not per frame): reference_frames = 114, reference_encode_s = 12.188, reference_encode_ms_per_frame = 106.913, probe_fit_s_all_cells = 9.789, probe_fits = 27, check_frames = 3, check_min_identical = 1.000
