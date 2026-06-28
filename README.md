# SafeStreet Vision: Computer Vision Pipeline

## Description

SafeStreet Vision is a collaborative computer vision project that explores the complete workflow of image processing and analysis. The project combines image enhancement, feature extraction, classification, object detection, and image segmentation techniques to demonstrate how computer vision can be applied to real-world scenarios.

A key aspect of this project is the development of a **custom dataset** created by the team. Images and video frames were collected, processed, and organized specifically for the project, allowing experiments to be performed on data prepared entirely by the team.

The project is divided into five main parts:

* **Part 1:** Image Filtering and Enhancement
* **Part 2:** Edge Detection
* **Part 3:** Image Classification
* **Part 4:** Object Detection
* **Part 5:** Image Segmentation

---

## Technologies Used

* Python
* OpenCV
* NumPy
* Matplotlib
* Scikit-learn
* Jupyter Notebook
* Computer Vision Techniques
* Machine Learning

---

## Features

### Dataset Development

* Created and organized a custom dataset for computer vision experiments
* Extracted image frames from video recordings
* Generated multiple degraded image datasets for testing and evaluation
* Prepared datasets for filtering, classification, detection, and segmentation tasks

### Part 1: Image Filtering and Enhancement

* Generated synthetic image degradations
* Applied Gaussian noise and salt-and-pepper noise
* Simulated motion blur and brightness variations
* Enhanced and restored degraded images

### Part 2: Edge Detection

* Applied edge detection techniques to identify object boundaries
* Compared edge detection methods under different image conditions
* Evaluated the effect of image degradation on edge detection performance

### Part 3: Image Classification

* Preprocessed image data for classification
* Extracted image features
* Built and evaluated image classification models
* Analyzed classification performance

### Part 4: Object Detection

* Detected and localized objects within images
* Visualized detection results using bounding boxes
* Evaluated detection performance on the custom dataset

### Part 5: Image Segmentation

* Performed image segmentation to separate objects from the background
* Generated segmentation masks for visual analysis
* Compared segmentation results across different image conditions

---

## How to Run

1. Open the desired notebook in Google Colab or Jupyter Notebook.
2. Install the required dependencies from `requirements.txt`.
3. Run all notebook cells.

---

## Input

* Images collected for the custom dataset
* Extracted video frames
* Generated degraded image datasets

---

## Output

* Enhanced images
* Edge detection visualizations
* Image classification results
* Object detection results
* Segmentation masks
* Performance evaluation metrics

---

## Notes

* This project was developed as a collaborative group project.
* The team created a custom dataset by collecting and preparing images and video frames specifically for the project.
* Different team members contributed to various stages of the pipeline, including dataset preparation, image processing, classification, detection, and segmentation.
* A separate `requirements.txt` file is included for dependency installation.

---

## Future Improvements

* Train deep learning models on larger custom datasets
* Improve classification and detection accuracy
* Support real-time image and video processing
* Expand segmentation capabilities for multiple object classes
* Deploy the pipeline as an interactive web application

---

## Learning Outcomes

Through this project, we gained practical experience with:

* Dataset Collection and Preparation
* Image Processing
* Image Enhancement
* Edge Detection
* Image Classification
* Object Detection
* Image Segmentation
* Computer Vision
* Machine Learning Workflows
* Performance Evaluation
