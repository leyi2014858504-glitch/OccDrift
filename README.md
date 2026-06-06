# Embedding Drift — Unsupervised Anomaly Localization via Feature Perturbation

## Quick Start

```bash
pip install -r requirements.txt
```

## Repository Structure

### Core Modules

| File | Description |
|------|-------------|
| `classifier.py` | Feature extractor (ResNet-18/ViT with ImageNet normalization) |
| `verify_pipeline.py` | Occlusion + drift scoring + Otsu thresholding |
| `dclp_proposer_v2.py` | DCLP proposal generator |
| `textile_check.py` | Image I/O and color space utilities |
| `screen_eval.py` | Defect taxonomy and evaluation metrics |
| `baselines/patchcore.py` | PatchCore implementation (memory bank, anomaly map, box extraction) |

### Main Results (MSD Dataset)

```bash
# System C (PatchCore + drift/Otsu) vs YOLO vs baselines
python run_fair_comparison.py
```

### Ablation Studies

```bash
# Backbone comparison (ResNet-18/50, ViT-B/16, DINOv2)
python run_backbone_ablation.py

# Layer ablation (conv blocks vs avgpool)
python layer_ablation_oracle.py

# Oracle proposer ablation (GT boxes → drift upper bound)
python oracle_proposer_ablation.py

# Per-image Otsu vs global Otsu
python global_vs_perimage_otsu.py

# Dense drift evaluation
python dense_drift_eval.py
```

### Generalization (MVTec AD, Magnetic Tile)

```bash
# End-to-end System C on bottle / cable / MT tile
python run_generalization.py --dataset bottle
python run_generalization.py --dataset cable
python run_generalization.py --dataset mt

# Per-image box AUROC analysis
python box_level_auroc.py

# Percentile sweep (upper bound of per-image thresholding)
python percentile_sweep.py
```

## Datasets

- **MSD**: Industrial fabric defect dataset (oil / scratch / stain)
- **MVTec AD**: bottle, cable categories
- **Magentic Tile**: MT tile surface defects

Datasets are not included in the repository. Place them in the project root:

```
oil/           # MSD oil defect images
scratch/       # MSD scratch defect images
stain/         # MSD stain defect images
good/          # MSD normal images
MVTec/         # MVTec AD (bottle + cable)
Magentic Tile/ # MT tile dataset
```

## Reference

If you use this code, please cite our paper.
