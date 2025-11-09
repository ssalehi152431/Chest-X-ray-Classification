# Learning to Localize: A Weakly Supervised Deep Learning Framework with PCAM and Spatial Priors for Chest X-rays

## Overview
This repository contains the implementation of our ICCCNT 2025 paper **“Learning to Localize: A Weakly Supervised Deep Learning Framework with PCAM and Spatial Priors for Chest X-rays.”**
The project focuses on automated lesion localization and multi-label classification of thoracic diseases from chest radiographs (CXRs) using weak supervision.

Our approach introduces **Probabilistic Class Activation Mapping (PCAM)** and **spatial anatomical priors** to improve interpretability, localization accuracy, and diagnostic robustness—without requiring pixel-level lesion annotations.

## Highlights
- Weakly supervised learning: No bounding boxes or manual lesion masks required.
- PCAM pooling: Probabilistically integrates activation maps during training for better spatial consistency.
- Anatomical priors: Lung and heart regions are segmented and used to suppress irrelevant background activations.
- DenseNet-based backbone: Efficient high-level feature extraction for thoracic disease classification.
- Validated on CheXpert dataset: Achieves competitive AUC scores across multiple disease classes.

## Project Structure
```
├── .gitignore
├── metrics.py              # Evaluation utilities (AUC, accuracy, etc.)
├── Pytorch_base.ipynb      # Training notebook for baseline and experiments
├── README.md               # This file
├── requirements.txt        # Python dependencies
├── test.py                 # Inference and evaluation script
├── torch2onnx.py           # Convert trained model to ONNX format
├── train.py                # Main training script
├── vnopenai.png            # Visualization banner or sample output
│
├── model/                  # Model architectures (DenseNet, SAM, PCAM modules)
├── config/                 # Configuration files and training setups
├── data/                   # Data loader, preprocessing, and paths
└── experiment/             # Logs, checkpoints, and evaluation outputs
```

## Methodology
### 1. Feature Extraction
A pre-trained **DenseNet-121** processes CXR images (3×256×256) to extract high-level spatial features.

### 2. Spatial Attention Module (SAM)
A convolutional attention block enhances discriminative spatial regions by weighting relevant pixels, improving lesion focus.

### 3. Anatomical Masking
A pre-trained **U-Net** model segments the left lung, right lung, and cardiac regions (trained on JSRT dataset).
These binary masks are combined to filter out non-anatomical background regions.

### 4. Probabilistic Class Activation Mapping (PCAM) Pooling
PCAM pooling aggregates feature activations probabilistically, generating smoother and more interpretable lesion maps compared to traditional CAM methods.

### 5. Classification
Aggregated features are passed through fully connected layers to predict probabilities for 14 thoracic diseases.
Loss re-weighting and label smoothing are used to handle class imbalance and uncertainty.

## Dataset
**CheXpert** — a large-scale chest X-ray dataset from Stanford Hospital containing 224,316 radiographs from 65,240 patients.
- 14 thoracic observations (e.g., Edema, Pleural Effusion, Atelectasis, Cardiomegaly, etc.)
- Official training/validation splits and uncertainty labels
- Weakly supervised evaluation using image-level labels only

Dataset link: [https://stanfordmlgroup.github.io/competitions/chexpert/](https://stanfordmlgroup.github.io/competitions/chexpert/)

## Installation
```bash
# Clone the repository
git clone https://github.com/ssalehi152431/Learning-to-Localize-PCAM.git
cd Learning-to-Localize-PCAM

# Create a virtual environment (optional)
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

## Training and Evaluation
### Train the model
```bash
python train.py --config config/train.json
```
### Evaluate on validation set
```bash
python test.py --weights experiment/best_model.pth
```
### Export to ONNX (optional)
```bash
python torch2onnx.py --weights experiment/best_model.pth
```

## Results
| Disease          | Reported AUC | Experimental AUC |
|------------------|--------------|------------------|
| Pleural Effusion | 0.964 | 0.9226 |
| Atelectasis      | 0.909 | 0.7983 |
| Consolidation    | 0.957 | 0.9287 |
| Edema            | 0.958 | 0.9036 |
| Cardiomegaly     | 0.910 | 0.8453 |
| **Mean AUC**     | — | **0.88** |

The model achieves strong performance across most pathologies, maintaining interpretability and efficient weakly supervised training.

## How It Works
1. Input CXR → DenseNet feature extraction
2. SAM highlights salient regions
3. U-Net mask isolates lung/heart areas
4. PCAM pooling aggregates features probabilistically
5. Final classifier outputs multi-label disease probabilities
6. PCAM heatmaps visualize lesion localization

## Reference Implementation
If you wish to replicate or extend this framework:
- Modify model configurations under `/config/`
- Adjust data paths in `/data/`
- Use the provided Jupyter notebook `Pytorch_base.ipynb` for reproducible training

## Citation
If you use this repository, please cite:

> P. Datta, S. Salehin, A. J. Islam, S. Paul, and S. Das,
> *“Learning to Localize: A Weakly Supervised Deep Learning Framework with PCAM and Spatial Priors for Chest X-rays,”*
> 16th IEEE International Conference on Computing, Communication and Networking Technologies (ICCCNT 2025), pp. 1–7, 2025.

## Contact
For inquiries or collaborations:
**Sultanus Salehin** — [salehin.iut@gmail.com](mailto:salehin.iut@gmail.com)
GitHub: [https://github.com/ssalehi152431](https://github.com/ssalehi152431)

