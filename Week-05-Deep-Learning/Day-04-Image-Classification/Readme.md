Week 5 Day 4 - Deep Neural Network for Image Classification
Assignment Overview
Implementation of deep neural networks from scratch for image classification using the cat vs non-cat dataset. The assignment involves building both a 2-layer neural network and a flexible L-layer deep neural network, comparing their performance, and testing with custom images.

Part 1: Dataset Exploration and Preprocessing
Description
Loading and understanding the cat vs non-cat dataset, preprocessing images for neural network input, and visualizing sample images.

Dataset Information
Dataset	Training Examples	Test Examples	Image Size	Task
Cat vs Non-Cat	209	50	64x64x3	Binary Classification
Key Preprocessing Steps
Flattening images from 3D (64,64,3) to 1D vectors (12288,1)

Normalizing pixel values by dividing by 255

Reshaping data to (features, samples) format

Part 2: Two-Layer Neural Network
Architecture
LINEAR -> RELU -> LINEAR -> SIGMOID

Layer Details
Layer	Type	Input Shape	Output Shape	Activation
Layer 1	Hidden	(12288, m)	(7, m)	ReLU
Layer 2	Output	(7, m)	(1, m)	Sigmoid
Key Functions Implemented
Function	Purpose
initialize_parameters	Initialize weights and biases
linear_activation_forward	Forward propagation with activation
compute_cost	Calculate binary cross-entropy loss
linear_activation_backward	Backward propagation
update_parameters	Gradient descent update
Hyperparameters
Learning Rate: 0.0075

Iterations: 3000

Hidden Layer Size: 7 neurons

Random Seed: 1

Part 3: L-Layer Deep Neural Network
Architecture
[LINEAR -> RELU]*(L-1) -> LINEAR -> SIGMOID

Flexible Architecture Design
This implementation supports any number of hidden layers, making it adaptable to different problem complexities.

Example Architecture
Layer	Type	Input Shape	Output Shape	Activation
Layer 1	Hidden	(12288, m)	(20, m)	ReLU
Layer 2	Hidden	(20, m)	(7, m)	ReLU
Layer 3	Hidden	(7, m)	(5, m)	ReLU
Layer 4	Output	(5, m)	(1, m)	Sigmoid
Function Overview
Function	Purpose
initialize_parameters_deep	Initialize parameters for L layers
L_model_forward	Forward propagation through all layers
compute_cost	Calculate loss
L_model_backward	Backward propagation through all layers
update_parameters	Update all parameters
predict	Make predictions on new data
Part 4: Model Comparison
Performance Comparison
Model	Architecture	Complexity	Use Case
2-Layer NN	Single hidden layer	Simple	Basic classification
L-Layer NN	Multiple hidden layers	Complex	Advanced pattern recognition
Training Observations
Cost decreases steadily with iterations for both models

L-layer model captures more complex patterns but requires more computation

Both models converge to classification accuracy above 70%

Part 5: Testing with Custom Images
Implementation
The final section allows testing the trained model with user-provided images.

Process
Load custom image

Convert to RGB

Resize to 64x64 pixels

Flatten to vector

Normalize pixel values

Run prediction through trained model

Display result with confidence

Image Preprocessing
Step	Operation	Purpose
1	Convert to RGB	Ensure 3 channels
2	Resize to 64x64	Match training data
3	Flatten to (12288,1)	Neural network input format
4	Divide by 255	Normalize to [0,1] range
Key Concepts Learned
Neural Network Fundamentals
Forward propagation through multiple layers

Activation functions (ReLU, Sigmoid)

Backward propagation and gradient computation

Parameter initialization strategies

Cost function minimization

Deep Learning Best Practices
Data preprocessing and normalization

Layer architecture design

Hyperparameter tuning

Model evaluation and comparison

Reproducibility (random seeds)

Common Challenges
Challenge	Solution
Vanishing gradients	Use ReLU activation
Slow convergence	Normalize input data
Overfitting	Reduce hidden units or layers
Poor predictions	Increase training iterations
Image format issues	Convert and resize properly
Setup Instructions
Prerequisites
text
pip install numpy matplotlib h5py scipy pillow
Required Files
File	Description
dnn_app_utils_v3.py	Utility functions for DNN
train_catvnoncat.h5	Training dataset
test_catvnoncat.h5	Test dataset
Folder Structure
text
lab18/
├── dnn_app_utils_v3.py
├── notebook.ipynb
├── train_catvnoncat.h5
├── test_catvnoncat.h5
└── test.png
Troubleshooting
Common Issues and Solutions
Issue	Solution
ModuleNotFoundError	Install missing packages
FileNotFoundError	Check file paths and names
ANTIALLAS error	Use Image.Resampling.LANCZOS
Memory errors	Reduce batch size or image size
Slow training	Reduce iterations or layer size
Python Environment Setup
text
conda create -n ai-bootcamp python=3.9
conda activate ai-bootcamp
pip install numpy matplotlib h5py scipy pillow
Technical Details
DNN Architecture Code Structure
text
def two_layer_model(X, Y, layers_dims, learning_rate, num_iterations):
    # Initialize parameters
    # Loop for gradient descent
        # Forward propagation
        # Compute cost
        # Backward propagation
        # Update parameters
    # Return trained parameters
Prediction Pipeline
text
Input Image → Preprocess → Forward Propagation → Prediction
Results and Output
Expected Outputs
Section	Expected Result
Data Loading	209 training, 50 test images
Preprocessing	Shape: (12288, m)
Training Cost	Decreasing over iterations
Test Image	Cat/Non-cat classification
Visualization
Training cost vs iterations plot

Sample images with predictions

Custom image testing results

Assignment Checklist
□ Dataset loaded and explored
□ Images flattened and normalized
□ Two-layer neural network implemented
□ L-layer neural network implemented
□ Models trained successfully
□ Cost convergence verified
□ Predictions on test set made
□ Custom image tested
□ All functions completed
□ Code runs without errors
References
Deep Learning Specialization - Andrew Ng

Python Documentation

NumPy Documentation

Matplotlib Documentation

PIL Documentation

Author
Jazib Faisal
PureLogics (AI Bootcamp Student)