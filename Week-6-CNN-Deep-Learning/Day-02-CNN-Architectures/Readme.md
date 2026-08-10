Week 6 Day 2 - CNN Architectures: VGG16, VGG19, ResNet, InceptionNet, XceptionNet
Assignment Overview
This assignment focuses on understanding and implementing state-of-the-art Convolutional Neural Network (CNN) architectures used in the ImageNet competition. The primary objective is to build these architectures from scratch using Keras Functional API and understand their key innovations.

Part 1: Understanding CNN Architectures
Description
Implementation and analysis of popular CNN architectures including VGG16, VGG19, ResNet, InceptionNet, and XceptionNet. Each architecture represents a significant milestone in computer vision and deep learning.

Architectures Covered
Architecture	Year	Key Innovation	Total Layers	Parameters
VGG16	2014	Simple stacking of 3x3 convolutions	16	~138 Million
VGG19	2014	Deeper version of VGG16	19	~144 Million
ResNet	2015	Skip connections to solve vanishing gradient	50+	~25 Million
InceptionNet	2014	Multi-level feature extraction with parallel convolutions	22	~6.8 Million
XceptionNet	2016	Depthwise separable convolutions	71	~22 Million
Part 2: VGG16 Implementation
Description
VGG16 was published in 2014 and is one of the simplest CNN architectures used in the ImageNet competition. Its key characteristics include:

Total 16 layers with learnable weights and biases

13 convolutional layers stacked sequentially

3 dense layers for classification

Increasing pattern of filters (64 to 512)

Max pooling layers for feature extraction

Architecture Details
text
Input: 224x224x3
    ↓
Block 1: [Conv 64] × 2 → MaxPool
    ↓
Block 2: [Conv 128] × 2 → MaxPool
    ↓
Block 3: [Conv 256] × 3 → MaxPool
    ↓
Block 4: [Conv 512] × 3 → MaxPool
    ↓
Block 5: [Conv 512] × 3 → MaxPool
    ↓
Flatten → Dense(4096) → Dense(4096) → Dense(1000)
Implementation Code
python
from keras.layers import Input, Conv2D, MaxPooling2D
from keras.layers import Dense, Flatten
from keras.models import Model

_input = Input((224, 224, 3))

# Block 1: 64 filters
conv1 = Conv2D(64, (3, 3), padding="same", activation="relu")(_input)
conv2 = Conv2D(64, (3, 3), padding="same", activation="relu")(conv1)
pool1 = MaxPooling2D((2, 2))(conv2)

# Block 2: 128 filters
conv3 = Conv2D(128, (3, 3), padding="same", activation="relu")(pool1)
conv4 = Conv2D(128, (3, 3), padding="same", activation="relu")(conv3)
pool2 = MaxPooling2D((2, 2))(conv4)

# Block 3: 256 filters
conv5 = Conv2D(256, (3, 3), padding="same", activation="relu")(pool2)
conv6 = Conv2D(256, (3, 3), padding="same", activation="relu")(conv5)
conv7 = Conv2D(256, (3, 3), padding="same", activation="relu")(conv6)
pool3 = MaxPooling2D((2, 2))(conv7)

# Block 4: 512 filters
conv8 = Conv2D(512, (3, 3), padding="same", activation="relu")(pool3)
conv9 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv8)
conv10 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv9)
pool4 = MaxPooling2D((2, 2))(conv10)

# Block 5: 512 filters
conv11 = Conv2D(512, (3, 3), padding="same", activation="relu")(pool4)
conv12 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv11)
conv13 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv12)
pool5 = MaxPooling2D((2, 2))(conv13)

# Dense layers
flat = Flatten()(pool5)
dense1 = Dense(4096, activation="relu")(flat)
dense2 = Dense(4096, activation="relu")(dense1)
output = Dense(1000, activation="softmax")(dense2)

vgg16_model = Model(inputs=_input, outputs=output)
Part 3: VGG19 Implementation
Description
VGG19 is a similar architecture to VGG16 with three additional convolutional layers. The key difference is that VGG19 has 4 convolutional layers in blocks 3, 4, and 5 (compared to 3 in VGG16).

Architecture Details
text
Input: 224x224x3
    ↓
Block 1: [Conv 64] × 2 → MaxPool
    ↓
Block 2: [Conv 128] × 2 → MaxPool
    ↓
Block 3: [Conv 256] × 4 → MaxPool  ← Extra layer
    ↓
Block 4: [Conv 512] × 4 → MaxPool  ← Extra layer
    ↓
Block 5: [Conv 512] × 4 → MaxPool  ← Extra layer
    ↓
Flatten → Dense(4096) → Dense(4096) → Dense(1000)
Implementation Code
python
from keras.layers import Input, Conv2D, MaxPooling2D
from keras.layers import Dense, Flatten
from keras.models import Model

_input = Input((224, 224, 3))

# Block 1: 64 filters
conv1 = Conv2D(64, (3, 3), padding="same", activation="relu")(_input)
conv2 = Conv2D(64, (3, 3), padding="same", activation="relu")(conv1)
pool1 = MaxPooling2D((2, 2))(conv2)

# Block 2: 128 filters
conv3 = Conv2D(128, (3, 3), padding="same", activation="relu")(pool1)
conv4 = Conv2D(128, (3, 3), padding="same", activation="relu")(conv3)
pool2 = MaxPooling2D((2, 2))(conv4)

# Block 3: 256 filters - 4 conv layers
conv5 = Conv2D(256, (3, 3), padding="same", activation="relu")(pool2)
conv6 = Conv2D(256, (3, 3), padding="same", activation="relu")(conv5)
conv7 = Conv2D(256, (3, 3), padding="same", activation="relu")(conv6)
conv8 = Conv2D(256, (3, 3), padding="same", activation="relu")(conv7)
pool3 = MaxPooling2D((2, 2))(conv8)

# Block 4: 512 filters - 4 conv layers
conv9 = Conv2D(512, (3, 3), padding="same", activation="relu")(pool3)
conv10 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv9)
conv11 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv10)
conv12 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv11)
pool4 = MaxPooling2D((2, 2))(conv12)

# Block 5: 512 filters - 4 conv layers
conv13 = Conv2D(512, (3, 3), padding="same", activation="relu")(pool4)
conv14 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv13)
conv15 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv14)
conv16 = Conv2D(512, (3, 3), padding="same", activation="relu")(conv15)
pool5 = MaxPooling2D((2, 2))(conv16)

# Dense layers
flat = Flatten()(pool5)
dense1 = Dense(4096, activation="relu")(flat)
dense2 = Dense(4096, activation="relu")(dense1)
output = Dense(1000, activation="softmax")(dense2)

vgg19_model = Model(inputs=_input, outputs=output, name="VGG19")
Key Differences Between VGG16 and VGG19
Feature	VGG16	VGG19
Total Layers	16	19
Convolutional Layers	13	16
Dense Layers	3	3
Total Parameters	~138M	~144M
Block 3 Layers	3	4
Block 4 Layers	3	4
Block 5 Layers	3	4
Part 4: ResNet (Residual Networks)
Description
ResNet introduced the concept of skip connections to solve the vanishing gradient problem and degradation problem in deep networks. The key insight is that adding residual blocks does not hurt performance because the network can learn identity mapping.

Vanishing Gradient Problem
In deep networks, gradients become extremely small as they backpropagate through many layers, causing early layers to learn very slowly or stop learning altogether.

Skip Connections
text
    x
    │
    ├──→ [Weight Layer] → ReLU → [Weight Layer] ──┐
    │                                              │
    │                                              ├──→ ReLU → Output
    │                                              │
    └──────────── Identity (Skip Connection) ──────┘
Mathematical Formulation
Without skip connection:

text
A3 = ReLU(W2 · A2 + b2)
With skip connection:

text
A3 = ReLU(W2 · A2 + b2 + A1)
Why ResNet Works
With L2 regularization, W2 and b2 become close to zero

In the worst case, A3 = ReLU(A1)

Since A1 is from ReLU, A1 ≥ 0

Therefore, A3 = A1 (identity mapping)

Additional layers learn something useful or copy input (no harm)

ResNet Variants
Architecture	Layers	Key Use
ResNet34	34	Relatively shallow
ResNet50	50	Most popular for transfer learning
ResNet101	101	Very deep, high accuracy
ResNet152	152	Extreme depth (original paper)
Part 5: InceptionNet (GoogleNet)
Description
InceptionNet, also known as GoogleNet, was the winning model of the 2014 ImageNet challenge. It introduced inception modules that perform multi-level feature extraction.

Inception Module
text
Input Feature Map
        │
    ┌───┼───┬───┬────┐
    │   │   │   │    │
  1×1   3×3 5×5  3×3
  Conv  Conv Conv  MaxPool
    │   │   │   │    │
    └───┴───┴───┴────┘
        │
    Concatenate
        │
    Output (Diverse Features)
Key Features
Inception modules as fundamental building blocks

Multi-level feature extraction with different convolution sizes

1x1 convolutions for dimensionality reduction

Auxiliary classifiers for injecting gradients at lower layers

Benefits of 1x1 Convolutions
Dimensionality reduction

Preserves spatial information

Reduces computational cost

Acts as a bottleneck layer

Part 6: Transfer Learning and Feature Extraction
Description
Transfer learning involves using pre-trained models trained on large datasets (like ImageNet) and adapting them to new tasks with limited data.

Pretrained Models Available
python
from keras.applications import VGG16, VGG19, ResNet50, InceptionV3, Xception

# Load pretrained models
vgg16 = VGG16(weights='imagenet', include_top=False)
vgg19 = VGG19(weights='imagenet', include_top=False)
resnet50 = ResNet50(weights='imagenet', include_top=False)
inception = InceptionV3(weights='imagenet', include_top=False)
xception = Xception(weights='imagenet', include_top=False)
Image Preprocessing Functions
Model	Input Size	Preprocessing Function
VGG16/19	224x224	vgg16.preprocess_input
ResNet50	224x224	resnet50.preprocess_input
InceptionV3	299x299	inception_v3.preprocess_input
Xception	299x299	xception.preprocess_input
Prediction Function Example
python
from keras.applications.vgg19 import decode_predictions, preprocess_input
from keras.preprocessing import image
import numpy as np

def load_and_preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

def predict_image(model, img_path):
    img = load_and_preprocess_image(img_path)
    preds = decode_predictions(model.predict(img, verbose=0), top=3)[0]
    
    for class_id, class_name, prob in preds:
        print(f"{class_name}: {prob*100:.2f}%")
Part 7: Dataset Setup
Kaggle Dataset Download
python
from google.colab import files
files.upload()  # Upload kaggle.json

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Download flowers dataset
!kaggle datasets download -d alxamaev/flowers-recognition
!unzip flowers-recognition.zip -d flowers/
Key Learnings
CNN Architectures
VGG networks use simple stacking of 3x3 convolutions

Deeper networks suffer from vanishing gradient problem

ResNet solves this using skip connections

InceptionNet uses parallel convolutions for multi-scale features

XceptionNet uses depthwise separable convolutions for efficiency

Transfer Learning
Pretrained models capture general features from ImageNet

Feature extraction uses these features for new tasks

Fine-tuning adapts models to specific domains

Different models have different input size requirements

Model Comparison
Aspect	VGG	ResNet	Inception	Xception
Depth	16-19	34-152	22	71
Parameters	High	Medium	Low	Medium
Speed	Slow	Medium	Fast	Fast
Best For	Simple tasks	Deep networks	Complex patterns	Mobile/Edge
Setup Instructions
Prerequisites
bash
pip install tensorflow keras matplotlib seaborn pillow numpy pandas
pip install kaggle
Common Issues and Solutions
Issue	Solution
FileNotFoundError	Check dataset paths and extraction
Shape mismatch	Verify input size (224x224 or 299x299)
Preprocessing error	Use correct preprocess_input for model
Memory error	Reduce batch size or image dimensions
Exercises Completed
Built VGG16 from scratch using Keras Functional API

Built VGG19 from scratch with proper architecture

Loaded pretrained VGG16 and VGG19 models

Implemented image preprocessing and prediction functions

Tested models on flower dataset

Understood ResNet skip connections

Studied InceptionNet modules and 1x1 convolutions

Results
Model Performance on Flower Dataset
Using pretrained models on flower images:

VGG16: Correctly identified flowers with high confidence

VGG19: Similar performance to VGG16 with more parameters

ResNet50: Expected to perform better due to skip connections

InceptionV3: Good for fine-grained classification

Observations
Pretrained models effectively recognize flower categories

VGG models are computationally expensive

ResNet provides better depth without degradation

Inception models balance accuracy and efficiency

References
VGG Paper - Simonyan & Zisserman (2014)

ResNet Paper - He et al. (2015)

Inception Paper - Szegedy et al. (2014)

Xception Paper - Chollet (2016)

Keras Applications Documentation

Author
PureLogics AI Bootcamp Student
Week 6 Day 2 - CNN Architectures