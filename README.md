# Object Detection for Automated Waste Sorting

A computer vision project exploring automated waste classification and sorting through object detection and deep metric learning.

The project consists of two assignments that approach automated waste sorting from different perspectives:

1. **Waste Detection and Classification:** Identifying, localizing, and classifying multiple waste objects in an image using YOLOv5.
2. **Deep Metric Learning:** Learning meaningful visual representations of waste objects to identify similarities, retrieve visually similar items, and distinguish between different material categories.

## Project Overview

The project uses a dataset containing **10,464 images and 74,073 annotated bounding boxes**, covering six waste categories:

- Biodegradable
- Cardboard
- Glass
- Metal
- Paper
- Plastic

The dataset was audited for annotation quality, class imbalance, small objects, and probable near-duplicate images before model development.

## Assignment 1: Waste Object Detection

Implemented an object detection pipeline using **YOLOv5s (Ultralytics v7.0)** to detect and classify multiple waste objects within an image.

### Methodology
- Dataset inspection and annotation validation.
- Identification of class imbalance and probable near-duplicate images.
- Reproducible, stratified 70:15:15 train-validation-test split.
- Image augmentation using flips, brightness and contrast adjustments, blur, and noise.
- Transfer learning using pretrained YOLOv5s weights.
- Model training for 40 epochs using a Google Colab T4 GPU.
- Evaluation using precision, recall, mAP, confusion matrices, and per-class metrics.
- Qualitative evaluation through prediction visualizations and error analysis.

### Dataset Statistics
| Metric | Value |
|---|---:|
| Total images | 10,464 |
| Bounding boxes | 74,073 |
| Image resolution | 416 × 416 |
| Waste categories | 6 |
| Training images | 7,314 |
| Validation images | 1,565 |
| Test images | 1,585 |

### Test Results

| Metric | Score |
|---|---:|
| Precision | 0.71 |
| Recall | 0.55 |
| mAP@0.5 | 0.621 |

Glass achieved the highest per-class average precision (0.685), while cardboard was the weakest (0.535).

The evaluation revealed that the primary challenge was detecting small objects in crowded scenes rather than distinguishing between material categories.

### Detection Results

The following visualizations demonstrate the model's
performance on unseen test images.

#### Successful Detections
![Successful detections](results/detection/successful_detections.png)

#### Challenging Detection Scenarios
![Challenging detections](results/detection/challenging_cases.png)

#### Training Performance
![Training curves](results/detection/training_curves.png)

#### Confusion Matrix
![Confusion matrix](results/detection/confusion_matrix.png)

## Assignment 2: Deep Metric Learning

The second assignment explores visual similarity between waste objects using deep metric learning.

A **ResNet-34 backbone pretrained on ImageNet** is used to generate 128-dimensional feature embeddings for individual waste object crops.

### Methodology
- Object crops resized to 224 × 224 pixels.
- ResNet-34 feature extraction.
- 128-dimensional normalized embedding generation.
- Triplet loss for learning discriminative representations.
- Balanced batch sampling across all six waste categories.
- Semi-hard and hard negative mining.
- Cosine similarity for visual similarity retrieval.

### Applications
- Retrieval of visually similar waste objects.
- Nearest-neighbour-based classification.
- Clustering and visualization using UMAP or t-SNE.
- Identifying unfamiliar waste categories for manual review.

Evaluation metrics include Recall@K, mAP@R, NMI, silhouette score, and AUROC for unseen waste categories.

## Key Challenges and Observations

- Significant class imbalance, with biodegradable accounting for approximately 61% of bounding boxes.
- A large proportion of small objects, making localization challenging.
- Dense scenes causing missed detections and false positives.
- Visual similarities between certain materials, such as glass and plastic or paper and cardboard.
- Probable near-duplicate images requiring careful dataset splitting to reduce data leakage.

## Future Improvements

- Experimenting with higher input resolutions (e.g. 1280 pixels).
- Extending training duration and evaluating larger detection architectures.
- Improving detection performance on small and densely packed objects.
- Investigating annotation noise and mixed-class images.
- Further evaluating embedding quality and similarity retrieval performance.

## Technologies Used

- Python
- PyTorch
- YOLOv5
- Ultralytics
- ResNet-34
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- UMAP / t-SNE

---

**Project Focus:** Computer Vision | Object Detection | Deep Learning | Transfer Learning | Deep Metric Learning | Image Retrieval
