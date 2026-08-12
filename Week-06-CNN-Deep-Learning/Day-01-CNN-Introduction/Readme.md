Week 6 Day 1 - CNN Implementation on MNIST Dataset
Assignment Overview
This assignment focuses on implementing a Convolutional Neural Network (CNN) for handwritten digit recognition using the MNIST dataset. The objective was to build, train, and evaluate a CNN model while experimenting with architectural changes to understand their impact on performance.

Part 1: CNN Model Development
Description
Implementation of a CNN model using TensorFlow/Keras for classifying handwritten digits from the MNIST dataset. The assignment includes data preprocessing, model building, training, evaluation, and architectural experimentation.

Dataset Used
MNIST (Modified National Institute of Standards and Technology)

Dataset	Task	Image Size	Classes	Training Samples	Test Samples
MNIST	Classification	28x28 (grayscale)	10 (digits 0-9)	42,000	28,000
Data Distribution
The dataset is well-balanced with approximately 10% of samples for each digit class. The class distribution ranges from 9.03% for digit 5 to 11.15% for digit 1.

Key Features Implemented
Data preprocessing and normalization (pixel values scaled to 0-1 range)

One-hot encoding of labels

Train-validation split (90:10 ratio)

Convolutional Neural Network architecture

Batch Normalization for stable training

Dropout layers for regularization

Strided convolutions for downsampling

Early stopping to prevent overfitting

Model checkpointing to save best weights

Model Architecture
The original model consists of the following layers:

Conv2D (32 filters, 3x3 kernel, ReLU activation, same padding)

BatchNormalization

Conv2D (32 filters, 3x3 kernel, ReLU activation)

BatchNormalization

Conv2D (32 filters, 5x5 kernel, stride=2, ReLU activation)

MaxPooling2D (2x2)

BatchNormalization

Dropout (0.4)

Conv2D (64 filters, 3x3 kernel, stride=2, ReLU activation)

MaxPooling2D (2x2)

BatchNormalization

Conv2D (64 filters, 3x3 kernel, stride=2, ReLU activation)

Dropout (0.4)

Flatten

Dense (128 units, ReLU activation)

Dropout (0.4)

Dense (10 units, Softmax activation)

Part 2: Experimentation - Reducing Model Complexity
Exercise Description
The exercise required reducing the number of convolutional layers in the model to observe the impact on accuracy. The goal was to determine if a simpler model would maintain similar performance or if accuracy would decrease significantly.

Exercise Completed
Removed two convolutional layers from the original architecture

Reduced model from 5 to 3 convolutional layers

Adjusted dropout rates appropriately

Trained the simplified model

Compared results with the original model

Documented findings and conclusions

Results Comparison
Metric	Original Model (5 Layers)	Simplified Model (3 Layers)	Change
Validation Accuracy	98.90%	98.93%	+0.03%
Validation Loss	0.0413	0.0396	-0.0017
Total Parameters	~100,000	Less	Reduced
Key Findings
Reducing convolutional layers from 5 to 3 actually improved accuracy slightly (from 98.90% to 98.93%)

Validation loss decreased, indicating better generalization

The simplified model trained faster with fewer parameters

MNIST does not require deep networks to achieve excellent performance

Adding more layers does not always lead to better results

Conclusion
The experiment proved that simpler models can be more effective for datasets like MNIST. The 3-layer model achieved better accuracy with less complexity, demonstrating that more depth does not guarantee improved performance. This highlights the importance of experimenting with model architecture rather than assuming deeper networks are always better.

Setup Instructions
Prerequisites
text
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn
pip install pydot graphviz  # For model visualization
Required Libraries
python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, Dropout, MaxPooling2D, BatchNormalization
from tensorflow.keras.utils import to_categorical, plot_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
Training Configuration
Parameter	Value
Batch Size	128
Epochs	10
Optimizer	Adam
Loss Function	Categorical Crossentropy
Validation Split	10%
Early Stopping Patience	20 epochs
Results
Model Performance
Final Validation Accuracy: 98.93%

Final Validation Loss: 0.0396

Best Validation Accuracy: 98.93%

Best Validation Loss: 0.0396

Classification Report
All classes achieved precision, recall, and F1-scores above 0.98, with most classes above 0.99. Class 4 showed slightly lower performance at 0.98.

Key Learnings
Convolutional Neural Networks
Understanding convolution operations and feature extraction

Importance of filter sizes and number of filters

Role of pooling layers in dimensionality reduction

Effect of strides on spatial dimensions

Importance of Batch Normalization for training stability

Dropout as a regularization technique

Model Architecture
Designing CNN architectures for image classification

Trade-off between model complexity and performance

Effect of adding or removing layers

Importance of architectural experimentation

Training Best Practices
Data normalization for faster convergence

Early stopping to prevent overfitting

Model checkpointing to save best weights

Validation set for monitoring generalization

Using appropriate loss functions and optimizers

Experimentation
Importance of testing assumptions about model architecture

Evaluating the impact of architectural changes

Documenting and comparing results systematically

Drawing conclusions from empirical evidence

Troubleshooting
Common Issues and Solutions
Issue	Solution
ModuleNotFoundError: No module named 'tensorflow'	Install TensorFlow: pip install tensorflow
NameError: name 'plt' is not defined	Run the imports cell first
NameError: name 'train_df' is not defined	Run the data loading cell first
Variable name mismatches (X vs x)	Ensure consistent variable naming (use uppercase X)
Typo in layer names (Convo2D vs Conv2D)	Use correct spelling: Conv2D
Typo in parameter names (kernal vs kernel)	Use correct spelling: kernel_size, kernel_initializer
Kernel size format error (3x3 vs 3,3)	Use tuple format: (3, 3)
EarlyStopping typo (Earlystopping vs EarlyStopping)	Use correct capitalization: EarlyStopping
Colab-Specific Issues
Issue	Solution
Slow data loading	Use TensorFlow's built-in MNIST dataset
File not found	Check PATH configuration
Runtime disconnection	Restart runtime and run cells in order
Assignment Checklist
☑ Loaded and explored MNIST dataset
☑ Visualized class distribution
☑ Displayed sample images
☑ Preprocessed data (normalization, reshaping)
☑ Created train-validation split
☑ Built CNN model with BatchNormalization
☑ Compiled the model
☑ Trained the model with callbacks
☑ Visualized training history
☑ Evaluated model on validation set
☑ Generated classification report
☑ Visualized correct and incorrect predictions
☑ Simplified model (removed 2 conv layers)
☑ Compared results with original model
☑ Documented findings
☑ Added conclusion section
Files Structure
text
week6-day1-cnn-mnist/
├── notebook.ipynb                 # Main Jupyter notebook
├── README.md                      # This file
├── model.weights.h5              # Best model weights
├── model.png                      # Model architecture visualization
└── submission.csv                 # Test set predictions
Author
Jazib Faisal
PureLogics AI Bootcamp Student

References
Yann LeCun, MNIST Database: http://yann.lecun.com/exdb/mnist/

TensorFlow Documentation: https://www.tensorflow.org/

Keras Documentation: https://keras.io/

MNIST in Keras: https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data
