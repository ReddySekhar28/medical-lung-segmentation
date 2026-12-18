# Medical Lung Segmentation Using Deep Learning

A comparative study of four U-Net-based deep learning architectures for automatic lung segmentation in chest X-ray images, focusing on segmentation accuracy, computational efficiency, and cross-dataset generalization.

## Project Overview

Accurate lung-field segmentation is an important preprocessing task in medical image analysis. Manually identifying lung boundaries in chest X-rays can be time-consuming and subject to inter-observer variability.

This project implements and evaluates four deep learning architectures to automatically segment the left and right lung fields:

- U-Net
- Attention U-Net
- U-Net++
- Attention U-Net++

The models generate pixel-level lung segmentation masks from grayscale chest X-ray images.

**Note:** This project focuses exclusively on lung segmentation. It is not designed to diagnose tuberculosis, pneumonia, cancer, or other medical conditions.

## Objectives

- Develop and evaluate four U-Net-based segmentation architectures.
- Compare segmentation accuracy using Dice, IoU, HD95, ASD, precision, recall, and specificity.
- Analyze computational efficiency through parameter count, MACs, FLOPs, inference latency, throughput, and GPU memory consumption.
- Evaluate cross-dataset generalization using the JSRT dataset.
- Perform statistical comparisons between model predictions.

## Model Architectures

| Architecture | Description |
|---|---|
| U-Net | Encoder-decoder architecture with skip connections |
| Attention U-Net | Incorporates attention gates to emphasize relevant image regions |
| U-Net++ | Uses nested skip connections for multi-scale feature fusion |
| Attention U-Net++ | Combines attention mechanisms with nested skip connections |

## Datasets

### Internal Dataset

The internal dataset combines:

- Montgomery County Chest X-ray Dataset
- Shenzhen Chest X-ray Dataset

A patient-level split was used:

| Split | Number of Images |
|---|---:|
| Training | 492 |
| Validation | 105 |
| Internal Testing | 107 |
| **Total** | **704** |

Images were converted to grayscale and resized to 256 × 256 pixels. Corresponding binary lung masks were used as segmentation references.

### External Dataset: JSRT

External evaluation was performed using 247 images from the JSRT dataset.

- Original images: 2048 × 2048 pixels.
- PFS annotation-derived binary masks.
- Masks were generated using native annotation coordinates.
- Structural and visual alignment checks were performed.

**Annotation limitation:** The PFS masks are annotation-derived reference labels and should be considered proxy segmentation references rather than independently verified clinical ground truth.

## Training Configuration

| Parameter | Configuration |
|---|---|
| Input resolution | 256 × 256 |
| Image channels | 1 (grayscale) |
| Random seed | 42 |
| Batch size | 2 |
| Maximum epochs | 60 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Learning-rate scheduler | Cosine |
| Early stopping patience | 12 |
| Loss function | BCEDiceLoss |
| Mixed precision | Enabled |
| Feature channels | 32, 64, 128, 256, 512 |

### Data Augmentation

- Random horizontal flipping.
- Rotation within ±10 degrees.
- Affine scaling between 0.9 and 1.1.
- Brightness and contrast adjustments.

## Internal Test Results

The following results were obtained on the held-out internal test set.

| Metric | U-Net | Attention U-Net | U-Net++ | Attention U-Net++ |
|---|---:|---:|---:|---:|
| Dice ↑ | **0.9600** | 0.9586 | 0.9566 | 0.9591 |
| IoU ↑ | **0.9250** | 0.9225 | 0.9191 | 0.9235 |
| HD95 ↓ | **6.4040** | 6.5146 | 6.8512 | 6.5258 |
| ASD ↓ | **1.5472** | 1.6239 | 1.6912 | 1.5916 |
| Precision ↑ | 0.9743 | **0.9753** | 0.9698 | 0.9752 |
| Recall ↑ | **0.9485** | 0.9449 | 0.9465 | 0.9459 |
| Specificity ↑ | 0.9920 | **0.9923** | 0.9906 | 0.9923 |

**Key observation:** U-Net achieved the highest internal test Dice and IoU scores, along with the lowest HD95 and ASD values. Attention U-Net achieved the highest precision and specificity.

## External Evaluation: JSRT

Thresholds were selected using the internal validation dataset and then applied to the JSRT external dataset.

| Model | Threshold | Mean Dice | Mean IoU |
|---|---:|---:|---:|
| Attention U-Net | 0.48 | 0.9708 | 0.9434 |
| Attention U-Net++ | 0.47 | **0.9722** | **0.9461** |
| U-Net | 0.47 | 0.9718 | 0.9453 |
| U-Net++ | 0.49 | 0.9696 | 0.9413 |

**Key observation:** Attention U-Net++ achieved the highest mean Dice and IoU on the JSRT external evaluation. U-Net also demonstrated competitive external performance.

These results indicate that the architectures generalize well to this external dataset under the evaluation protocol. However, the annotation-derived nature of the JSRT reference masks must be considered when interpreting the results.

## Computational Efficiency

Benchmarking was performed using an NVIDIA RTX 3050 6GB Laptop GPU.

| Model | Parameters (M) | MACs (G) | FLOPs (G) | Latency (ms) | Throughput (images/s) | GPU Memory (MB) |
|---|---:|---:|---:|---:|---:|---:|
| U-Net | 7.76 | 13.71 | 27.42 | **8.79** | **113.82** | **92.90** |
| Attention U-Net | 7.85 | 13.99 | 27.99 | 10.43 | 95.91 | 108.25 |
| U-Net++ | 9.16 | 34.87 | 69.73 | 25.00 | 40.01 | 168.81 |
| Attention U-Net++ | 9.36 | 35.92 | 71.85 | 30.12 | 33.20 | 256.16 |

Benchmark configuration:
- Input resolution: 256 × 256.
- Batch size: 1.
- Warm-up iterations: 20.
- Timed iterations: 100.
- Repeated trials: 5 per model.
- CUDA event-based latency measurement.

**Key observation:** U-Net offered the lowest inference latency, highest throughput, and lowest measured GPU memory consumption among the four architectures.

## Statistical Analysis

The internal test predictions were further analyzed using:

- Paired Wilcoxon signed-rank tests.
- Holm correction for multiple comparisons.
- Paired bootstrap confidence intervals (10,000 resamples).
- Rank-biserial effect sizes.

For Dice, five of the six pairwise model comparisons were statistically significant after Holm correction. Attention U-Net versus Attention U-Net++ was not statistically significant (adjusted p = 0.0874).

## Project Structure

```text
medical-lung-segmentation/
│
├── configs/
│   └── config.yaml
│
├── scripts/
│   ├── training scripts
│   ├── evaluation scripts
│   ├── statistical analysis scripts
│   ├── efficiency benchmarking scripts
│   └── JSRT external evaluation scripts
│
├── src/
│   ├── dataset utilities
│   ├── model architectures
│   ├── loss functions
│   └── evaluation utilities
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The repository contains source code and configuration files. Dataset files, trained checkpoints, virtual environments, and generated experimental results are excluded.*

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ReddySekhar28/medical-lung-segmentation.git
cd medical-lung-segmentation
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**PyTorch note:** Install a PyTorch version compatible with your Python version and hardware. For GPU acceleration, select the appropriate CUDA-enabled installation from the official PyTorch installation guide.

## Reproducibility

The experiments use a fixed random seed, controlled dataset splits, consistent training configurations, and a common evaluation protocol across the four architectures.

Trained model checkpoints and experimental outputs are not included in this public source repository. The datasets must be obtained separately from their respective sources and organized according to the dataset paths expected by the project scripts.

## Key Findings

1. U-Net achieved the strongest overall internal test segmentation performance.
2. Attention U-Net++ achieved the highest external JSRT Dice score.
3. U-Net demonstrated the best computational efficiency.
4. U-Net++ architectures required greater computational resources.
5. Statistical testing was used to examine differences between model predictions.

## Limitations

- The study uses a specific combination of public chest X-ray datasets.
- JSRT reference masks are derived from PFS annotations and are not independently verified clinical ground truth.
- Computational benchmarks depend on the hardware and software environment.
- Further evaluation across additional datasets and clinical settings is necessary.
- This research does not establish clinical diagnostic performance.

## Future Work

- Evaluate the models on additional independent chest X-ray datasets.
- Investigate domain adaptation and image normalization strategies.
- Explore model compression and optimization for resource-constrained devices.
- Conduct additional robustness and uncertainty analyses.
- Investigate integration with downstream medical image analysis pipelines.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- OpenCV
- Pillow
- SciPy
- Scikit-learn
- Matplotlib
- CUDA

## Author

**Gorrolla Reddy Sekhar**

B.Tech Computer Science and Engineering (AI & ML)

Kalasalingam Academy of Research and Education

GitHub: [ReddySekhar28](https://github.com/ReddySekhar28)

LinkedIn: [Gorrolla Reddy Sekhar](https://www.linkedin.com/in/gorrolla-reddysekhar/)

## Repository

[Medical Lung Segmentation – GitHub](https://github.com/ReddySekhar28/medical-lung-segmentation)

## Disclaimer

This project is intended for academic and research purposes only. It is not a clinically validated medical device and must not be used as a substitute for professional medical judgment.
