# Review of in-context segmentation methods: INSID3 and competitors

## Summary tables

### Training-free, DINOv3-based (INSID3 family)

| Method | Encoder | Examples | Datasets | Metrics | Code |
| --- | --- | --- | --- | --- | --- |
| [**INSID3**](https://arxiv.org/abs/2603.28480) | DINOv3 ViT-L (304M), 1024×1024 input; the repo also supports S and B | 1-shot; 5-shot; `--shots` flag | COCO-20i, LVIS-92i, ISIC2018, Chest X-Ray, iSAID-5i, SUIM, PASCAL-Part, PACO-Part, PerMIS; SPair-71k (correspondence) | mIoU; PCK for correspondence | [github.com/visinf/INSID3](https://github.com/visinf/INSID3) |
| [**FoRIS**](https://arxiv.org/abs/2609.03384) | DINOv3 Large (304M), frozen | 1-shot and 5-shot | Same as INSID3 (without PerMIS) + Fundus and DeepGlobe | mIoU | [github.com/Xi-Mu-Yu/FoRIS](https://github.com/Xi-Mu-Yu/FoRIS) |
| [**DINO-KNN**](https://arxiv.org/abs/2611.28127) | DINOv3 ViT-L/16, 1024×1024; ablations with S/16 and B/16 | R = 1, 3, 5, …, 15 references; multiclass | COCO-20i, LVIS-92i, SUIM, iSAID-5i, CAMUS, FASS, PSFHS, **EndoVis17** | mIoU (mean ± std over 3 reference seeds) | Not released yet  |

### Training-free, DINOv2 + SAM

| Method | Encoder | Examples | Datasets | Metrics | Code |
| --- | --- | --- | --- | --- | --- |
| [**GF-SAM**](https://arxiv.org/abs/2410.06964) | DINOv2 + SAM (945M total) | 1-shot (+ few-shot) | PASCAL-5i, COCO-20i, FSS-1000, LVIS-92i, PASCAL-Part, PACO-Part; cross-domain: Deepglobe, ISIC2018, iSAID-5i | mIoU | [github.com/ANDYZAQ/GF-SAM](https://github.com/ANDYZAQ/GF-SAM) |
| [**Matcher**](https://arxiv.org/abs/2305.13310) | DINOv2 ViT-L/14 + SAM ViT-H, 518×518 input | 1-shot (+ "few-shot") | COCO-20i, FSS-1000, LVIS-92i, PASCAL-Part, PACO-Part, DAVIS 2016/2017 | mIoU; J, F, J&F for video | [github.com/aim-uofa/Matcher](https://github.com/aim-uofa/Matcher) |
| [**PerSAM / PerSAM-F**](https://arxiv.org/abs/2305.03048) | SAM (PerSAM-F trains only 2 parameters) | 1-shot | PerSeg (40 objects) + one-shot and VOS benchmarks | mIoU, bIoU | [github.com/ZrrSkywalker/Personalize-SAM](https://github.com/ZrrSkywalker/Personalize-SAM) |

### Trained in-context generalists

| Method | Encoder | Examples | Datasets | Metrics | Code |
| --- | --- | --- | --- | --- | --- |
| [**SegGPT**](https://arxiv.org/abs/2304.03284) | ViT-L (354M), trained as "in-context coloring" | 1 example; several via feature ensemble | COCO-20i, PASCAL-5i, FSS-1000 (not seen in training), video object segmentation | mIoU; J&F | [github.com/baaivision/Painter](https://github.com/baaivision/Painter) (SegGPT folder); HF weights [BAAI/seggpt-vit-large](https://huggingface.co/BAAI/seggpt-vit-large) |
| [**Painter**](https://arxiv.org/abs/2212.02499) | ViT (354M) | 1 prompt | Compared in INSID3 on LVIS, COCO, PASCAL-Part, PACO | mIoU | [github.com/baaivision/Painter](https://github.com/baaivision/Painter) |
| [**SegIC**](https://arxiv.org/abs/2311.14671) | Frozen DINOv2-L + trained decoder (310M) | 1-shot; VOS using the first frame as the example | COCO-20i, FSS-1000, DAVIS 2016/2017, YouTube-VOS 2018 | mIoU; J&F | [github.com/MengLcool/SEGIC](https://github.com/MengLcool/SEGIC) (weights on HF) |
| [**SINE**](https://arxiv.org/abs/2410.04842) | DINOv2-L (373M) + In-context Interaction + Matching Transformer; trained on ADE20K, COCO, Objects365 | Few-shot | Few-shot semantic, few-shot instance, VOS | mIoU / J&F | [github.com/aim-uofa/SINE](https://github.com/aim-uofa/SINE) |
| [**DiffewS**](https://arxiv.org/abs/2410.02369) | Stable Diffusion 2.1 (890M) | 1, 5 and 10-shot (KV fusion of support images) | COCO-20i, PASCAL-5i (in-domain), LVIS-92i (out-of-domain) | mIoU | [github.com/aim-uofa/DiffewS](https://github.com/aim-uofa/DiffewS) |

### Surgery-specific

| Method | Encoder | Examples | Datasets | Metrics | Code |
| --- | --- | --- | --- | --- | --- |
| [**CycleSAM**](https://arxiv.org/abs/2407.06795) | SAM with its encoder replaced by a ResNet50 self-supervised on surgical data (SurgMoCov2 / SurgDINO) + FPN | 1-shot | Endoscapes-Seg50, CaDIS | mIoU, mDice | No link found |
| [**DepSeg**](https://arxiv.org/abs/2512.05529) | Depth Anything V2 + SAM2 + DINOv3 | Template bank from the training set (1% to 100%), top-k = 7 | CholecSeg8k | Per-class IoU, mIoU | No link found |

## Key numbers

- **INSID3, 1-shot:** 55.1 mean mIoU over 9 benchmarks vs 47.6 for GF-SAM; e.g. COCO-20i 57.6, ISIC 54.4, Chest X-Ray 78.8.
- **INSID3, 5-shot:** 59.9 mean vs 52.8 for GF-SAM (the text says +6.1, which matches GF-SAM with their debiasing, 53.8).
- **Multi-shot in INSID3:** clustering and aggregation are unchanged; a target patch is kept only if its nearest neighbour falls inside the mask in at least ⌈k/2⌉ references, and the debiased prototypes of the references are averaged.
- **Encoders in INSID3 (COCO-20i, 1-shot):** DINOv3 57.6, Perception Encoder 48.4, DINOv2 45.1, Franca 39.2, Stable Diffusion 33.2.
- **FoRIS vs INSID3:** 58.1 vs 53.6 mean in 1-shot, 64.7 vs 59.9 in 5-shot, same backbone.
- **DINO-KNN vs INSID3:** 37.8 vs 36.1 at R=1; 56.2 vs 42.9 at R=15. INSID3 gains only +6.8 going from 1 to 15 references, DINO-KNN +18.4. DINO-KNN is also \~2× faster.
- **DepSeg on CholecSeg8k:** 35.9 mIoU vs 78.4 for fully supervised Mask2Former.
- **CycleSAM:** about half of the supervised mIoU with a single example (22.3 vs 45.0 on Endoscapes-Seg50).

## Implications for the project

- **Increasing-N experiment:** the most useful data point is DINO-KNN, which shows INSID3 improves little as references are added (its majority-vote rule is designed for few shots). Worth using as a baseline once its code is out, or reimplementing: it is a kNN over DINOv3 patches, so simple.
- **Multiclass:** INSID3 segments one class at a time; DINO-KNN is natively multiclass, closer to our case with many classes per frame.
- **Encoder swap:** the INSID3 repo supports DINOv3 S/B/L; the paper already ablates other encoders (DINOv2, PE, Franca, SD), a good starting point.
- **Surgical domain:** none of the generalist ICS methods is evaluated on CholecSeg8k, DSAD or SAR-RARP50; the only surgical dataset is EndoVis17 (in DINO-KNN). The surgical works (CycleSAM, DepSeg) do not compare against INSID3: room for a contribution.
- **Baselines usable right away (code available):** INSID3, FoRIS, GF-SAM, Matcher, PerSAM, SegGPT, SegIC.
