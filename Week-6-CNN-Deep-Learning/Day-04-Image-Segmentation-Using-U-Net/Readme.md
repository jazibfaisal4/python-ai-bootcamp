# Week 6 Day 4 - Image Segmentation with U-Net

## Assignment Overview

This assignment covers the fundamental concepts of image segmentation using the U-Net architecture. The work includes understanding the U-Net architecture, implementing it from scratch in TensorFlow/Keras, training on the Oxford-IIIT Pet Dataset, performing hyperparameter tuning, and removing backgrounds from pet images.

---

## Part 1: Understanding U-Net Architecture

### What is Image Segmentation?

Image segmentation is the process of assigning a label to every pixel in an image. Unlike image classification which assigns a single label to the entire image, segmentation provides pixel-wise predictions.

**Types of Segmentation:**
- **Semantic Segmentation:** All pixels of the same class get the same label
- **Instance Segmentation:** Differentiates between individual objects of the same class
- **Panoptic Segmentation:** Combines both semantic and instance segmentation

**U-Net is primarily used for Semantic Segmentation.**

### The U-Net Architecture (Ronneberger et al., 2015)

**Why U-Net?**
- Designed specifically for biomedical image segmentation
- Uses a U-shaped architecture with skip connections
- Works well with limited training data
- Provides precise pixel-wise localization

#### Architecture Components:

| Component | Purpose |
|-----------|---------|
| **Encoder (Contracting Path)** | Captures context/features through convolution and pooling |
| **Decoder (Expansive Path)** | Enables precise localization through upsampling |
| **Skip Connections** | Preserve spatial information lost during downsampling |
| **Bottleneck** | Deepest layer with maximum feature extraction |

#### Encoder Block Structure:
Input
↓
Conv2D (3x3) + ReLU
↓
Conv2D (3x3) + ReLU
↓
BatchNormalization
↓
Dropout (optional)
↓
MaxPooling2D (2x2) ← Reduces spatial dimensions by half
↓
Skip Connection ← Saved for decoder

text

#### Decoder Block Structure:
Input from previous layer
↓
Conv2DTranspose (3x3, stride=2) ← Upsampling
↓
Concatenate with Skip Connection
↓
Conv2D (3x3) + ReLU
↓
Conv2D (3x3) + ReLU
↓
Output to next decoder block

text

#### Key Innovations:

| Feature | Why It Matters |
|---------|----------------|
| **Skip Connections** | Recover fine-grained spatial details lost during downsampling |
| **Transposed Convolutions** | Learnable upsampling instead of fixed interpolation |
| **Same Padding** | Maintains spatial dimensions throughout the network |
| **HeNormal Initialization** | Prevents vanishing/exploding gradients with ReLU |

---

## Part 2: Dataset and Preprocessing

### Dataset: Oxford-IIIT Pet Dataset

| Aspect | Information |
|--------|-------------|
| Source | Oxford University |
| Images | 7,349 images |
| Classes | 37 cat and dog breeds |
| Format | JPEG images, PNG masks |
| Segmentation | Trimap (Background, Pet, Boundary) |

### Data Loading

```python
def LoadData(path1, path2):
    # Get image filenames
    imgs = sorted([f for f in os.listdir(path1) if f.endswith('.jpg')])
    # Get mask filenames
    masks = sorted([f for f in os.listdir(path2) if f.endswith('.png')])
    return imgs, masks
Data Preprocessing
python
def PreprocessData(img, mask, target_shape_img, target_shape_mask, path1, path2):
    # Initialize arrays
    X = np.zeros((m, i_h, i_w, i_c), dtype=np.float32)
    y = np.zeros((m, m_h, m_w, m_c), dtype=np.int32)
    
    # For each image:
    # 1. Load and resize image to target shape
    # 2. Normalize pixel values to [0, 1]
    # 3. Load and resize mask to target shape
    # 4. Shift mask values (1,2,3 → 0,1,2)
    
    return X, y
Class Mapping
Original Value	After Preprocessing	Class
1	0	Background
2	1	Pet
3	2	Boundary
Part 3: U-Net Implementation
Model Parameters
Parameter	Value	Description
Input Shape	(128, 128, 3)	RGB images
Filters (Base)	32	Starting number of filters
Filter Doubling	Yes	Doubles at each encoder block
Kernel Size	3x3	Standard for U-Net
Pooling	2x2	MaxPooling2D
Dropout	0.3	Applied in deeper layers
Output Classes	3	Background, Pet, Boundary
Encoder Block Implementation
python
def EncoderMiniBlock(inputs, n_filters=32, dropout_prob=0.3, max_pooling=True):
    # Two Conv2D layers with ReLU
    conv = Conv2D(n_filters, 3, activation='relu', padding='same', 
                  kernel_initializer='HeNormal')(inputs)
    conv = Conv2D(n_filters, 3, activation='relu', padding='same', 
                  kernel_initializer='HeNormal')(conv)
    
    # Batch Normalization
    conv = BatchNormalization()(conv)
    
    # Dropout for regularization
    if dropout_prob > 0:
        conv = Dropout(dropout_prob)(conv)
    
    # MaxPooling (optional for bottleneck)
    if max_pooling:
        next_layer = MaxPooling2D(pool_size=(2,2))(conv)
    else:
        next_layer = conv
    
    skip_connection = conv
    return next_layer, skip_connection
Decoder Block Implementation
python
def DecoderMiniBlock(prev_layer_input, skip_layer_input, n_filters=32):
    # Transposed convolution for upsampling
    up = Conv2DTranspose(n_filters, (3,3), strides=(2,2), padding='same')(prev_layer_input)
    
    # Concatenate with skip connection
    merge = concatenate([up, skip_layer_input], axis=3)
    
    # Two Conv2D layers
    conv = Conv2D(n_filters, 3, activation='relu', padding='same', 
                  kernel_initializer='HeNormal')(merge)
    conv = Conv2D(n_filters, 3, activation='relu', padding='same', 
                  kernel_initializer='HeNormal')(conv)
    return conv
Complete U-Net
python
def UNetCompiled(input_size=(128, 128, 3), n_filters=32, n_classes=3):
    inputs = Input(input_size)
    
    # Encoder
    block1 = EncoderMiniBlock(inputs, n_filters, dropout_prob=0, max_pooling=True)
    block2 = EncoderMiniBlock(block1[0], n_filters*2, dropout_prob=0, max_pooling=True)
    block3 = EncoderMiniBlock(block2[0], n_filters*4, dropout_prob=0, max_pooling=True)
    block4 = EncoderMiniBlock(block3[0], n_filters*8, dropout_prob=0.3, max_pooling=True)
    block5 = EncoderMiniBlock(block4[0], n_filters*16, dropout_prob=0.3, max_pooling=False)
    
    # Decoder
    ublock6 = DecoderMiniBlock(block5[0], block4[1], n_filters * 8)
    ublock7 = DecoderMiniBlock(ublock6, block3[1], n_filters * 4)
    ublock8 = DecoderMiniBlock(ublock7, block2[1], n_filters * 2)
    ublock9 = DecoderMiniBlock(ublock8, block1[1], n_filters)
    
    # Output layer
    conv9 = Conv2D(n_filters, 3, activation='relu', padding='same', 
                   kernel_initializer='he_normal')(ublock9)
    conv10 = Conv2D(n_classes, 1, padding='same')(conv9)
    
    model = tf.keras.Model(inputs=inputs, outputs=conv10)
    return model
Part 4: Training Configuration
Hyperparameters
Parameter	Value	Description
Epochs	10	Training iterations (increased from 5)
Batch Size	32	Samples per batch
Optimizer	Adam	Adaptive Moment Estimation
Learning Rate	0.001	Default Adam learning rate
Loss Function	SparseCategoricalCrossentropy	with from_logits=True
Train/Test Split	80/20	Training/Validation split
Training Code
python
# Compile model
unet.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Train with 10 epochs
results = unet.fit(
    X_train, y_train,
    batch_size=32,
    epochs=10,
    validation_data=(X_valid, y_valid)
)
Learning Rate Schedules
Schedule	When to Use
Constant LR	Simple tasks, limited compute
Step Decay	Reduce LR at fixed intervals
Exponential Decay	Smooth LR reduction
ReduceLROnPlateau	Reduce when validation loss plateaus
Part 5: Results
Training Progress (10 Epochs)
Epoch	Train Loss	Train Accuracy	Val Loss	Val Accuracy
1	~0.51	~81%	~0.41	~84%
2	~0.39	~86%	~0.37	~87%
3	~0.34	~88%	~0.35	~88%
4	~0.31	~89%	~0.34	~88%
5	~0.28	~90%	~0.34	~88%
6-10	~0.25	~91%	~0.35	~88%
Performance Comparison
Model	Epochs	Validation Accuracy
Original (5 epochs)	5	87.4%
Improved (10 epochs)	10	~88.5%
Part 6: Model Saving and Loading
Saving Methods
python
# Method 1: Complete model (recommended)
unet.save('unet_model_complete.h5')

# Method 2: Weights only
unet.save_weights('unet_weights.weights.h5')

# Method 3: Architecture only
model_json = unet.to_json()
with open('unet_architecture.json', 'w') as f:
    f.write(model_json)
Loading Methods
python
# Load complete model
loaded_model = tf.keras.models.load_model('unet_model_complete.h5')

# Load weights into new model
new_model = UNetCompiled(input_size=(128,128,3), n_filters=32, n_classes=3)
new_model.load_weights('unet_weights.weights.h5')
Part 7: Background Removal Function
Implementation
python
def remove_background(image_path, model, output_path='output.png'):
    # Load image
    original = Image.open(image_path)
    original_size = original.size
    
    # Preprocess
    img = original.resize((128, 128))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    
    # Predict
    pred = model.predict(img, verbose=0)
    mask = tf.argmax(pred[0], axis=-1).numpy()
    
    # Create binary mask (pet = 1, background = 0)
    binary_mask = np.zeros_like(mask, dtype=np.uint8)
    binary_mask[mask != 0] = 255
    
    # Resize mask to original size
    mask_pil = Image.fromarray(binary_mask)
    mask_resized = mask_pil.resize(original_size, Image.NEAREST)
    mask_array = np.array(mask_resized)
    
    # Create RGBA image with transparent background
    result = np.zeros((original_size[1], original_size[0], 4), dtype=np.uint8)
    result[:, :, :3] = np.array(original)
    result[:, :, 3] = mask_array  # Pet visible, background transparent
    
    # Save
    Image.fromarray(result, 'RGBA').save(output_path)
    return result
Example Usage
python
# Remove background from random pet image
random_index = np.random.randint(0, len(img))
image_path = os.path.join(path1, img[random_index])
result = remove_background(image_path, loaded_model, 'random_pet_nobg.png')
Part 8: Practice Exercises
Exercise 1: Hyperparameter Tuning
Objective: Improve model accuracy by changing hyperparameters.

Tasks:

Try different epoch values (5, 10, 20, 50)

Test different batch sizes (16, 32, 64)

Experiment with different learning rates

Compare validation accuracy for each

Skills Demonstrated:

Understanding hyperparameter impact

Systematic experimentation

Performance evaluation

Exercise 2: Model Saving
Objective: Save the trained model weights in multiple formats.

Tasks:

Save complete model as .h5 file

Save only weights as .weights.h5

Save architecture as JSON

Verify files are saved correctly

Skills Demonstrated:

Model persistence

File handling

Different serialization formats

Exercise 3: Background Removal
Objective: Load the saved model and remove background from pet images.

Tasks:

Load the saved model

Pick random pet images

Predict segmentation masks

Remove backgrounds and save transparent PNGs

Skills Demonstrated:

Model loading

Image processing

Mask generation and application

Exercise 4: Data Augmentation
Objective: Implement data augmentation to improve generalization.

Tasks:

Apply rotation (20°)

Apply horizontal/vertical shifts

Apply zoom

Apply horizontal flips

Skills Demonstrated:

Augmentation pipeline

Preventing overfitting

Generalization improvement

Exercise 5: Loss Function Experimentation
Objective: Try different loss functions and compare results.

Loss Functions:

Loss	Best For
Binary Crossentropy	Binary segmentation
Categorical Crossentropy	Multi-class segmentation
Dice Loss	Imbalanced datasets
IoU Loss	Overlap-based metrics
Skills Demonstrated:

Loss function understanding

Performance comparison

Segmentation metrics

Part 9: Key Learnings
U-Net Concepts
Encoder-decoder architecture with skip connections

Transposed convolution for upsampling

Batch normalization for stable training

Dropout for regularization

Image Segmentation
Pixel-wise classification

Binary vs multi-class segmentation

Trimap segmentation (background, object, boundary)

Mask generation and visualization

Training Concepts
Learning rate selection

Batch size impact

Epoch number trade-offs

Validation split importance

TensorBoard for visualization

Model Optimization
Hyperparameter tuning

Data augmentation

Loss function selection

Model checkpointing

Early stopping

Setup Instructions
Prerequisites
bash
# Install required packages
pip install tensorflow numpy matplotlib pillow scikit-learn
pip install imageio
Environment Setup
Component	Requirement
Platform	Google Colab or Jupyter Notebook
Runtime	GPU recommended
Python	3.8+
RAM	12GB+ recommended
Storage	1GB+ for dataset
Dataset Download
bash
# Download Oxford-IIIT Pet Dataset
!wget -q http://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
!wget -q http://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz
!tar -xzf images.tar.gz && tar -xzf annotations.tar.gz
Common Issues and Solutions
Issue	Solution
CUDA out of memory	Reduce batch size or image size
Slow training	Use GPU runtime in Colab
Low accuracy	Increase epochs, add augmentation
Overfitting	Add dropout, reduce model size
Shape mismatch error	Check image and mask shapes match
DeprecationWarning	Update to newer API syntax
File not found	Verify dataset paths are correct
References
Papers
U-Net: Convolutional Networks for Biomedical Image Segmentation - Ronneberger et al., 2015

https://arxiv.org/abs/1505.04597

Articles
U-Net Explained - Towards Data Science

The Illustrated U-Net - GitHub

Documentation
TensorFlow/Keras Documentation

https://www.tensorflow.org/

Pillow Documentation

https://pillow.readthedocs.io/

Matplotlib Documentation

https://matplotlib.org/

Dataset
Oxford-IIIT Pet Dataset

http://www.robots.ox.ac.uk/~vgg/data/pets/

Author
Jazib Faisal
PureLogics AI Bootcamp
Week 6 Day 4 - Image Segmentation with U-Net

