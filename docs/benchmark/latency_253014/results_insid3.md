| Model | Classes | Refs | Median (ms) | p95 (ms) | FPS (median) | pre (ms) | encode (ms) | cluster (ms) | match (ms) | refine (ms) | compose (ms) | Clusters (median) | Peak GPU (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INSID3 DINOv3-L (study build) per-class N=4 bilinear | 8 | 32 | 365.6 | 1304.2 | 2.73 | 17.3 | 35.8 | 272.6 | 37.3 | 0.3 | 1.0 | 13 | 2789 |
| Linear probe DINOv3-L (study build) per-class (N=4) | 8 | 32 | 53.1 | 61.5 | 18.84 | 15.0 | 35.7 | 0.0 | 1.3 | 0.0 | 1.1 | nan | 2414 |
| INSID3 DINOv3-S per-class N=4 bilinear | 8 | 32 | 278.3 | 324.4 | 3.59 | 17.5 | 7.3 | 231.2 | 21.3 | 0.3 | 1.0 | 4 | 1052 |
| Linear probe DINOv3-S per-class (N=4) | 8 | 32 | 22.0 | 22.9 | 45.41 | 12.5 | 7.2 | 0.0 | 1.3 | 0.0 | 1.0 | nan | 602 |
| INSID3 DINOv3-B per-class N=4 bilinear | 8 | 32 | 294.9 | 326.0 | 3.39 | 17.2 | 13.2 | 235.2 | 28.2 | 0.3 | 1.0 | 4 | 1694 |
| Linear probe DINOv3-B per-class (N=4) | 8 | 32 | 28.2 | 37.7 | 35.45 | 12.9 | 13.0 | 0.0 | 1.3 | 0.0 | 1.0 | nan | 1289 |
| INSID3 SurgeNetXL-S per-class N=4 bilinear | 8 | 32 | 301.0 | 354.0 | 3.32 | 17.4 | 7.0 | 248.2 | 29.4 | 0.3 | 1.0 | 21 | 1052 |
| Linear probe SurgeNetXL-S per-class (N=4) | 8 | 32 | 35.8 | 36.8 | 27.93 | 19.6 | 12.2 | 0.0 | 2.3 | 0.0 | 1.7 | nan | 586 |
| INSID3 SurgeNetXL-B per-class N=4 bilinear | 8 | 32 | 286.0 | 397.8 | 3.50 | 17.4 | 12.1 | 220.6 | 33.1 | 0.3 | 1.0 | 13 | 1694 |
| Linear probe SurgeNetXL-B per-class (N=4) | 8 | 32 | 26.8 | 27.5 | 37.35 | 12.5 | 11.9 | 0.0 | 1.3 | 0.0 | 1.1 | nan | 1258 |
| INSID3 SurgeNetXL-L per-class N=4 bilinear | 8 | 32 | 286.5 | 305.7 | 3.49 | 17.4 | 32.3 | 189.7 | 44.1 | 0.3 | 1.0 | 31 | 2788 |
| Linear probe SurgeNetXL-L per-class (N=4) | 8 | 32 | 48.9 | 49.8 | 20.44 | 14.5 | 32.1 | 0.0 | 1.3 | 0.0 | 1.1 | nan | 2372 |
| INSID3 LemonFM stage 3 per-class N=4 bilinear | 8 | 32 | 291.1 | 310.8 | 3.44 | 17.2 | 16.6 | 227.0 | 28.9 | 0.3 | 1.0 | 2 | 2115 |
| Linear probe LemonFM stage 3 per-class (N=4) | 8 | 32 | 32.0 | 40.5 | 31.25 | 13.3 | 16.4 | 0.0 | 1.3 | 0.0 | 1.0 | nan | 1882 |
| INSID3 LemonFM stage 4 per-class N=4 bilinear | 8 | 32 | 162.4 | 225.9 | 6.16 | 17.5 | 18.1 | 38.0 | 87.8 | 0.3 | 1.1 | 174 | 1500 |
| Linear probe LemonFM stage 4 per-class (N=4) | 8 | 32 | 33.4 | 42.0 | 29.91 | 13.3 | 17.8 | 0.0 | 1.3 | 0.0 | 1.1 | nan | 1500 |

Setup dinov3_l (not per frame): encoder = dinov3_l, tau = 0.600, alpha = 0.200, svd_components = 500, basis_columns = 1024, feature_grid = 64, channels = 1024, reference_frames = 32, reference_encode_s = 6.529, reference_encode_ms_per_frame = 204.017, probe_fit_s_all_cells = 6.341, probe_fits = 8, check_frames = 3, check_min_identical = 1.000
Setup dinov3_s (not per frame): encoder = dinov3_s, tau = 0.600, alpha = 0.200, svd_components = 188, basis_columns = 384, feature_grid = 64, channels = 384, reference_frames = 32, reference_encode_s = 1.508, reference_encode_ms_per_frame = 47.110, probe_fit_s_all_cells = 1.379, probe_fits = 8, check_frames = 3, check_min_identical = 1.000
Setup dinov3_b (not per frame): encoder = dinov3_b, tau = 0.600, alpha = 0.200, svd_components = 375, basis_columns = 768, feature_grid = 64, channels = 768, reference_frames = 32, reference_encode_s = 2.701, reference_encode_ms_per_frame = 84.415, probe_fit_s_all_cells = 1.570, probe_fits = 8, check_frames = 3, check_min_identical = 1.000
Setup surgenetxl_s (not per frame): encoder = surgenetxl_s, tau = 0.600, alpha = 0.200, svd_components = 188, basis_columns = 384, feature_grid = 64, channels = 384, reference_frames = 32, reference_encode_s = 2.200, reference_encode_ms_per_frame = 68.735, probe_fit_s_all_cells = 1.311, probe_fits = 8, check_frames = 3, check_min_identical = 1.000
Setup surgenetxl_b (not per frame): encoder = surgenetxl_b, tau = 0.600, alpha = 0.200, svd_components = 375, basis_columns = 768, feature_grid = 64, channels = 768, reference_frames = 32, reference_encode_s = 2.570, reference_encode_ms_per_frame = 80.311, probe_fit_s_all_cells = 1.419, probe_fits = 8, check_frames = 3, check_min_identical = 1.000
Setup surgenetxl_l (not per frame): encoder = surgenetxl_l, tau = 0.600, alpha = 0.200, svd_components = 500, basis_columns = 1024, feature_grid = 64, channels = 1024, reference_frames = 32, reference_encode_s = 3.260, reference_encode_ms_per_frame = 101.876, probe_fit_s_all_cells = 1.391, probe_fits = 8, check_frames = 3, check_min_identical = 1.000
Setup lemonfm_s3 (not per frame): encoder = lemonfm_s3, tau = 0.600, alpha = 0.200, svd_components = 375, basis_columns = 768, feature_grid = 64, channels = 768, reference_frames = 32, reference_encode_s = 6.459, reference_encode_ms_per_frame = 201.858, probe_fit_s_all_cells = 1.160, probe_fits = 8, check_frames = 3, check_min_identical = 1.000
Setup lemonfm_s4 (not per frame): encoder = lemonfm_s4, tau = 0.600, alpha = 0.200, svd_components = 500, basis_columns = 1024, feature_grid = 32, channels = 1536, reference_frames = 32, reference_encode_s = 3.782, reference_encode_ms_per_frame = 118.193, probe_fit_s_all_cells = 1.531, probe_fits = 8, check_frames = 3, check_min_identical = 1.000
