# DriftSense: AI-Powered Navigation-Error Recovery for Wafer Inspection

**Team FALCONS** · Chennai Institute of Technology · SEMICON INDIA 2026 (Problem Statement 02 - APPLIED MATERIALS)

DriftSense finds a known high-zoom **reference pattern** inside a wider, low-zoom **search image** of a semiconductor wafer and returns the pattern's center `(x, y)` in search-image pixels. It does this with a small learned **Siamese cross-correlation network** (SiamFC-style) instead of classical pixel template matching. A wafer inspection tool whose stage has drifted can use that coordinate to re-localize without a full re-alignment cycle.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Solution Overview](#solution-overview)
3. [Architecture](#architecture)
4. [Dataset](#dataset)
5. [Repository Structure](#repository-structure)
6. [Setup](#setup)
7. [Usage](#usage)
8. [Results](#results)
9. [Failure Analysis and Limitations](#failure-analysis-and-limitations)
10. [Team and My Role](#team-and-my-role)
11. [References](#references)
12. [License](#license)

---

## Problem Statement

**DRIFT-SENSE: AI-Powered Navigation-Error Recovery for Wafer Inspection Tools**

| Aspect | Description |
| --- | --- |
| **Industrial need** | Wafer inspection and metrology tools revisit exact site coordinates thousands of times per day, across hundreds of dies per wafer, for process control and defect metrology. |
| **Cause of navigation errors** | Mechanical motion stages accumulate drift from thermal expansion, cleanroom vibration and mechanical slack, so the tool lands several pixels away from the intended site. |
| **Core challenge** | Dense, highly periodic structures (DRAM memory arrays, FinFET gates) contain hundreds of visually identical repeats per frame. Classical template matching becomes ambiguous because many locations match almost equally well. |
| **Objective** | Locate a **10× scaled reference image** inside a larger **search image** precisely. Where matches tie, pick the one closest to the search center. |

**Inputs and output**

- **Reference image:** 1000 × 1000 px at **1 nm/pixel**, covering a 1 µm × 1 µm field of view
- **Search image:** 1000 × 1000 px at **10 nm/pixel**, covering a 10 µm × 10 µm field of view
- The reference therefore occupies a **100 × 100 px** footprint inside the search image.
- **Output:** the predicted center `(x, y)` of that footprint, in original search-image pixel coordinates

---

## Solution Overview

We treat drift recovery as a **visual-search problem**: the question is "where is this known reference in the current frame?", so the stage does not need to be re-homed from scratch.

- **Similarity learning:** a single shared-weight CNN embeds both images, and the embeddings are correlated, which makes the network a trainable stand-in for normalized cross-correlation (NCC).
- **End-to-end differentiable:** a soft-argmax head turns the correlation heatmap into a continuous `(x, y)`, so the whole pipeline trains directly on pixel error. There are no hand-tuned correlation thresholds.
- **Built for periodic layouts:** on periodic layouts the usual failure is several equally good matches rather than no match. A Gaussian heatmap loss term explicitly penalizes probability mass on look-alike peaks.
- **Small enough to deploy:** the model has 60,656 parameters (about 248 KB as PyTorch weights, about 250 KB as ONNX). It ships with a standalone CLI script that can run as an inline recovery step inside existing tool-control software.

---

## Architecture

### Pipeline

```text
 Reference (1000×1000, 1 nm/px)            Search (1000×1000, 10 nm/px)
              │                                        │
   resize → 51×51 template                  resize → 512×512
   (keeps the 10× physical scale)                      │
              │                                        │
              ▼                                        ▼
     ┌─────────────────────── Shared CNN backbone ───────────────────────┐
     │ ConvBlock(1→16, k5, s2)            /2                             │
     │ ConvBlock(16→32, k3) + MaxPool     /4                             │
     │ ConvBlock(32→64, k3) + MaxPool     /8                             │
     │ ConvBlock(64→64, k3)                                              │
     │ (each ConvBlock = Conv2d → BatchNorm2d → ReLU)                    │
     └───────────────────────────────────────────────────────────────────┘
              │ template features                      │ search features
              │ [B, 64, t, t]                          │ [B, 64, H, W]
              └──────────────┐            ┌────────────┘
                             ▼            ▼
              Depth-wise cross-correlation (grouped F.conv2d,
              template features used as a per-channel kernel)
                             │
                   mean over channels → response map
                             │
              Bilinear upsampling → 512×512 heatmap
                             │
                  Soft-argmax (softmax over all pixels,
                  expected value of normalized x, y)
                             │
              (x_norm, y_norm) ∈ [0,1] × original width/height
                             │
                             ▼
                  Predicted center (x, y) in px
```

### Components

| Component | Detail |
| --- | --- |
| Backbone | 4 ConvBlocks with 16 → 32 → 64 → 64 channels and overall stride 8, shared between the reference and search branches |
| Matching | Depth-wise cross-correlation: the batch is folded into channels and one grouped `F.conv2d` performs the per-sample correlation |
| Heatmap | Channel-averaged response, bilinearly upsampled to the 512 × 512 search resolution |
| Localization head | Differentiable 2-D soft-argmax that outputs normalized coordinates |
| Loss | `L = MSE(pred_xy, gt_xy) + CE(heatmap, Gaussian(gt, σ = 8 px))` |
| Optimizer | Adam, lr = 1e-3, cosine-annealing schedule, batch size 8, 15 epochs |
| Model selection | Best checkpoint by validation pixel error |
| Augmentation | Gaussian noise on both images (σ = 0.01 on the template, 0.02 on the search) and ±10% brightness jitter on the search image |
| Parameters | **60,656** |
| Exports | `model/model_weights.pt` (PyTorch checkpoint with config) and `model/model.onnx` (opset 13, fixed shapes) |

### Configuration (`model/model_onnx_config.json`)

```json
{
  "SEARCH_SIZE": 512,
  "TEMPLATE_SIZE": 51,
  "SCALE_RATIO": 10.0,
  "BATCH_SIZE": 8,
  "EPOCHS": 15,
  "LR": 0.001,
  "ORIG_SIZE": 1000.0
}
```

`TEMPLATE_SIZE` is derived from the physical scale: the 100 px footprint × (512 / 1000) ≈ 51 px. The template and the resized search image therefore share the same nm-per-pixel scale.

### ONNX graph

| | Name | Shape |
| --- | --- | --- |
| Input | `template` | `[1, 1, 51, 51]` float32, grayscale, scaled to [0, 1] |
| Input | `search` | `[1, 1, 512, 512]` float32, grayscale, scaled to [0, 1] |
| Output | `pred_xy` | `[1, 2]`: normalized `(x, y)`; multiply by the original search width and height to get pixels |

---

## Dataset

The model was trained on synthetically generated FinFET reference/search pairs with exact ground truth.

| Item | Value |
| --- | --- |
| Total pairs | 750 |
| Train / Validation / Test | 525 / 105 / 120 |
| Reference image | 1000 × 1000 px, 1 nm/px |
| Search image | 1000 × 1000 px, 10 nm/px |
| Reference footprint in search | 100 × 100 px |
| Reference rotation | small random rotation (about ±1.7°) |
| Structure | FinFET |
| Labels | Bounding box `(x1, y1, x2, y2)`, center `(center_x, center_y)`, `rotation_deg` |

📦 **Download the prepared dataset (ZIP):** [Google Drive](https://drive.google.com/file/d/1ZcJWSi2OezJA0FAOx6Z53Lhhq-bNXYoG/view?usp=sharing)

The training notebook expects the extracted folder to contain `train.csv`, `valid.csv`, `test.csv` and `train/`, `valid/`, `test/` subfolders, each holding `reference/` and `search/` directories.

### How the generator works (`generate_dataset.py`)

From a single 1000 × 1000 search image, the generator produces 15 reference images and a `ground_truth.csv`:

1. **Candidate scan:** every 100 × 100 window on a 10 px grid gets an **edge score**, the mean absolute horizontal plus vertical gradient. Higher scores indicate more structure.
2. **Site selection:**
   - 8 **border/edge-rich** sites, taken in order of edge score with centers at least 130 px apart
   - 7 **random** sites with centers at least 100 px from every other site (seeded with `SEED = 42`)
3. **Reference synthesis:** each 100 × 100 crop at 10 nm/px is upsampled with nearest-neighbour resampling to 1000 × 1000 px (1 nm/px, which reproduces the 10× zoom). It is then rotated by a random angle in **[−1.7°, +1.8°]** with bicubic resampling, keeping the canvas size.
4. **Ground truth:** the label is the crop's original position in the search image, which rotation does not change. With `x2 = x1 + 99` and `y2 = y1 + 99`, the exact geometric center is `((x1 + x2) / 2, (y1 + y2) / 2)`, for example `x1 = 600` gives `center_x = 649.5`.

`ground_truth.csv` columns:

```text
reference_id, reference_filename, search_image, x1, y1, x2, y2,
center_x, center_y, search_nm_per_pixel, reference_nm_per_pixel,
reference_fov_nm, search_fov_nm, rotation_deg
```

---

## Repository Structure

```text
Drift_Sense_AI-Powered-Navigation-Error-Recovery/
├── README.md
├── LICENSE                        # MIT
├── requirements.txt               # Full Colab environment freeze
├── generate_dataset.py            # Dataset generator (same file as src/generate_dataset.py)
├── inference.py                   # Standalone inference CLI (copy of src/inference.py)
│
├── src/
│   ├── Falcons_model_train.ipynb  # End-to-end training, evaluation and ONNX export (Google Colab)
│   ├── generate_dataset.py
│   └── inference.py
│
├── model/
│   ├── model_weights.pt           # Best PyTorch checkpoint ({model_state_dict, config})
│   ├── model.onnx                 # ONNX export (opset 13)
│   └── model_onnx_config.json     # Preprocessing and training config
│
├── dataset/
│   └── README.md                  # Dataset summary and download link
│
├── result/
│   ├── training_curve.png         # Loss and pixel-error curves
│   ├── test_pair.png              # Sample reference/search pair
│   ├── test_predictions_30.png    # 30 test predictions vs. ground truth
│   ├── model_size.png             # Weights and ONNX size
│   ├── Falcons_model_training_video.mp4
│   └── README.md                  # Demo video link
│
├── failure_analysis/
│   ├── README.md                  # Repeated-pattern ambiguity case study
│   └── failure_test_case.png
│
├── solution_presentation/
│   ├── FALCONS_PS02.pdf           # Hackathon solution deck
│   └── README.md
│
└── references/
    └── README.md                  # Research references
```

---

## Setup

### Prerequisites

- Python 3.10 or later
- A CUDA GPU is optional. Training was done on a Colab GPU (NVIDIA T4 class), and inference runs on CPU in under a second.

### 1. Clone the repository

```bash
git clone https://github.com/Roshni-K6/Drift_Sense_AI-Powered-Navigation-Error-Recovery.git
cd Drift_Sense_AI-Powered-Navigation-Error-Recovery
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 3. Install dependencies

**Minimal (recommended for inference and dataset generation):**

```bash
pip install torch torchvision numpy pillow
# optional: ONNX runtime inference
pip install onnx onnxruntime
# optional: notebook / plotting
pip install pandas matplotlib jupyter
```

**Full environment:**

```bash
pip install -r requirements.txt
```

> `requirements.txt` is a freeze of the Google Colab environment. It pins CUDA 12.8 builds of PyTorch (`torch==2.11.0+cu128`) and includes packages that the project does not use. On a local machine without CUDA 12.8, install PyTorch for your platform from [pytorch.org](https://pytorch.org/get-started/locally/) first and use the minimal install above.

---

## Usage

### Inference (PyTorch)

```bash
python inference.py \
    --reference path/to/reference.png \
    --search    path/to/search.png \
    --weights   model/model_weights.pt
```

> **Note:** `--weights` defaults to `model_weights.pt` in the **same directory as the script**. The weights live in `model/`, so either pass `--weights model/model_weights.pt` as shown or copy the file next to `inference.py`.

**Output**, the predicted center in original search-image pixels:

```text
498.68,485.15
```

**Programmatic use:**

```python
from inference import localize

x, y = localize("reference.png", "search.png", weights_path="model/model_weights.pt")
```

Inference steps: convert both images to grayscale → resize the reference to 51 × 51 and the search image to 512 × 512 → scale to [0, 1] → run the forward pass → soft-argmax → scale the normalized coordinates by the original search width and height.

### Inference (ONNX Runtime)

```python
import numpy as np, onnxruntime as ort
from PIL import Image

sess = ort.InferenceSession("model/model.onnx")
ref    = Image.open("reference.png").convert("L")
search = Image.open("search.png").convert("L")
W, H = search.size

t = np.asarray(ref.resize((51, 51), Image.BILINEAR),     np.float32)[None, None] / 255.0
s = np.asarray(search.resize((512, 512), Image.BILINEAR), np.float32)[None, None] / 255.0

x_norm, y_norm = sess.run(["pred_xy"], {"template": t, "search": s})[0][0]
print(f"{x_norm * W:.2f},{y_norm * H:.2f}")
```

### Generate a dataset

```bash
python generate_dataset.py --search input/search15.png --output output
```

| Argument | Default | Description |
| --- | --- | --- |
| `--search` | `input/search15.png` | Path to a **1000 × 1000** grayscale search image. Other sizes are rejected. |
| `--output` | `output` | Directory for the reference PNGs and `ground_truth.csv` |

This writes 15 files, `reference_211.png` to `reference_225.png`, plus `ground_truth.csv`. The starting ID 211 is hard-coded in the script. To build a larger dataset, run the generator over several search images and merge the CSVs.

### Train the model

1. Open `src/Falcons_model_train.ipynb` in **Google Colab** with a GPU runtime.
2. Put the prepared dataset ZIP in Google Drive as `MyDrive/DriftSense_Prepared.zip`, or edit `ZIP_PATH` in Cell 1.
3. Run all cells. The notebook:
   - mounts Drive, extracts the data and auto-discovers the dataset root
   - builds the datasets and loaders with augmentation
   - defines the Siamese localizer and the dual loss
   - trains for 15 epochs and saves the best checkpoint by validation error
   - evaluates on the test split (mean, median and 90th-percentile error, success rate at 5/10/20/50 px, and error by rotation)
   - writes the standalone `inference.py`, visualizes 30 test predictions and exports to ONNX
4. Outputs are written to `/content/outputs/`: `model_weights.pt`, `model.onnx`, `model_onnx_config.json`, `inference.py` and `example_predictions.png`.

---

## Results

These numbers come directly from the training notebook's recorded outputs.

### Training

| Metric | Value |
| --- | --- |
| Epochs | 15 |
| Best validation pixel error | **275.2 px** (epoch 13) |
| Final train / val loss | 9.83 / 10.72 |

![Training curves](result/training_curve.png)

### Held-out test set (120 pairs, original 1000 × 1000 pixel space)

| Metric | Value |
| --- | --- |
| Mean error | **289.4 px** |
| Median error | 263.8 px |
| 90th percentile | 550.8 px |
| Success @ 5 px / 10 px | 0.0% / 0.0% |
| Success @ 20 px | 0.8% |
| Success @ 50 px | 4.2% |

| \|rotation\| bucket | Mean error |
| --- | --- |
| 0° – 0.3° | 288.1 px |
| 0.3° – 0.7° | 309.2 px |
| > 0.7° | 269.7 px |

![30 test predictions](result/test_predictions_30.png)

### Interpretation

- The pipeline is complete, trainable and deployable: validation error went down during training, and the model is exported to PyTorch and ONNX with a working CLI.
- **Localization accuracy is a baseline and is not production-grade.** Errors of a few hundred pixels on a 1000 px image mean the model often lands on a structurally similar region rather than the exact site. The solution deck makes the same point.
- The model has **not yet been benchmarked head-to-head against a classical NCC baseline**. That comparison is the immediate next step.

### Model footprint

| Artifact | Size |
| --- | --- |
| Trainable parameters | 60,656 |
| `model_weights.pt` | ~248 KB |
| `model.onnx` | ~250 KB |

📽️ **Demo / training video:** [Google Drive](https://drive.google.com/file/d/1EsBORXQLjaT6hq72Nqd0d_Md71xIXMom/view?usp=sharing) (also in `result/Falcons_model_training_video.mp4`)

---

## Failure Analysis and Limitations

See [`failure_analysis/README.md`](failure_analysis/README.md) for a full case study.

**Representative failure: repeated-pattern ambiguity (65.2 px error)**

- The search image is highly periodic, and the reference pattern is not globally unique.
- The model identifies the correct **structural family** but picks the **wrong repeated instance** next to the true site.
- The problem is therefore **site disambiguation**, not pattern recognition. When two sites look identical within the field of view, image information alone may not be enough.

**Known limitations and next steps**

- Accuracy is far from sub-pixel. Planned improvements are more data and epochs, a deeper backbone, multi-scale features and a peak-sharpening (temperature-scaled) soft-argmax.
- The "closest to search center" tie-break from the problem statement is not yet encoded explicitly. A center prior on the heatmap would address it directly.
- The model is trained only on FinFET-style data. DRAM layouts still need data and evaluation.
- The model uses fixed input sizes (51 × 51 template, 512 × 512 search) and a batch size of 1 in ONNX.
- An NCC baseline comparison is still to be done.

---

## Team and My Role

**Team FALCONS**, Chennai Institute of Technology (III Year), IESA DeepTech Hackathon 2026, Problem Statement 02: DriftSense.

| Role | Name |
| --- | --- |
| Team Leader | Roshni K |
| Member 1 | **Venkadalakshmi R** |
| Member 2 | Shandini M |
| Member 3 | V Harini |

### My role: Dataset Generation (Venkadalakshmi R, Member 1)

I was responsible for the **synthetic dataset pipeline** that the model is trained and evaluated on, implemented in [`generate_dataset.py`](generate_dataset.py):

- **Physically consistent scale modelling:** each reference is built at 1 nm/pixel from a 100 × 100 search crop at 10 nm/pixel, reproducing the 10× zoom relationship between the inspection tool's high- and low-magnification captures.
- **Structure-aware site selection:** an edge-score (gradient-magnitude) scan ranks every candidate window, so the dataset includes structure-rich, border-heavy sites as well as random sites. Minimum-distance constraints keep the sites distinct.
- **Realistic perturbation:** small random rotations (about ±1.7°) with bicubic resampling simulate stage and scan misalignment, while the ground-truth coordinates stay tied to the original, unrotated crop location.
- **Exact ground truth:** the generator records the bounding box, sub-pixel geometric center, pixel scales, fields of view and rotation for every reference in a `ground_truth.csv` that the training notebook consumes directly.
- **Dataset assembly:** these outputs fed the 750-pair FinFET dataset (525 / 105 / 120 split) used for training, validation and testing.

---

## References

1. [A statistical model of signal–noise in scanning electron microscopy](https://www.researchgate.net/publication/51625528_A_statistical_model_of_signal-noise_in_scanning_electron_microscopy)
2. [ScienceDirect: S0304399125000907](https://www.sciencedirect.com/science/article/pii/S0304399125000907)
3. [A novel adaptive noise model selection framework for blind denoising of SEM images](https://www.sciencedirect.com/science/article/pii/S0952197625008711)
4. [Image Matching by Normalized Cross-Correlation](https://www.researchgate.net/publication/224641323_Image_Matching_by_Normalized_Cross-Correlation)
5. Bertinetto et al., *Fully-Convolutional Siamese Networks for Object Tracking* (SiamFC), ECCV Workshops 2016. This is the architectural inspiration for the cross-correlation design.

📑 **Solution presentation:** [`solution_presentation/FALCONS_PS02.pdf`](solution_presentation/FALCONS_PS02.pdf) · [Google Drive](https://drive.google.com/file/d/18dZCMpj1gpP0vjVDoLPTJHA0CxXucrxL/view?usp=sharing)

---

## License

Released under the [MIT License](LICENSE). © 2026 Roshni-K6 and Team FALCONS.
