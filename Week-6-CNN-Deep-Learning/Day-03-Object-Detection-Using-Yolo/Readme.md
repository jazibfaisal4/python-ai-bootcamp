Week 6 Day 3 - Object Detection with YOLO
Assignment Overview
This assignment focuses on implementing object detection using YOLOv8 on a self-driving cars dataset. The work covers data loading, annotation visualization, and inference using pre-trained YOLO models.

Part 1: Dataset Preparation and Exploration
Description
Loading and exploring the self-driving cars dataset containing images of urban driving scenes with five object classes: cars, trucks, pedestrians, bicycles, and traffic lights.

Dataset Information
Aspect	Details
Source	Kaggle - Self Driving Cars Dataset
Format	Pascal VOC (xmin, ymin, xmax, ymax)
Classes	5 (car, truck, person, bicycle, traffic light)
Class IDs	1:car, 2:truck, 3:person, 4:bicycle, 5:traffic light
Data Structure	Images folder + labels_train.csv
Data Loading and Visualization
Loaded annotations using pandas

Implemented random image selection

Visualized bounding boxes using PIL

Displayed class labels on images

Exercise Completed
Successfully completed the object detection visualization exercise which involved:

Loading labels_train.csv into pandas DataFrame

Randomly selecting an image from the dataset

Reading image files from self-driving-cars/images/

Filtering annotations for the selected image

Drawing bounding boxes with class labels using PIL.ImageDraw

Displaying the annotated image

Part 2: YOLOv8 Implementation
Description
Implementation of YOLOv8 for object detection on self-driving car images. The implementation covers model loading, inference, and result visualization.

YOLO Architecture Understanding
YOLO (You Only Look Once) performs object detection using a single forward pass through the neural network. Unlike traditional methods that scan images multiple times, YOLO processes the entire image at once, making it significantly faster and more efficient.

Model Used
Model	Size	Purpose
YOLOv8m (Medium)	49.7MB	Balance of speed and accuracy
Pre-trained on COCO	80 classes	Transfer learning ready
Inference Parameters
Parameter	Value	Purpose
conf	0.2	Confidence threshold for detections
iou	0.5	IoU threshold for NMS
save	True	Save annotated images
Key Features
Single forward pass detection

Non-Maximum Suppression (NMS) for duplicate removal

Confidence scoring for each detection

Real-time inference capabilities

Pretrained weights for transfer learning

Results and Performance
Image	Detections	Inference Time
Image 1	1 car, 1 truck	26.9ms
Image 2	4 cars, 3 traffic lights	26.9ms
Inference Output Format
python
# Sample detection output
{
    "object_type": "car",
    "coordinates": [124.69, 142.68, 148.78, 162.10],
    "confidence": 0.716,
    "class_id": 2.0
}
Processing Speed Breakdown
Stage	Time
Preprocessing	83.2ms
Inference	26.9ms
Postprocessing	35.1ms
Total	~145ms per image
Key Learnings
Object Detection Concepts
Understanding of bounding box formats (Pascal VOC vs YOLO)

Confidence scores and their interpretation

IoU (Intersection over Union) for box evaluation

NMS for removing duplicate detections

Difference between single-stage and two-stage detectors

YOLO Specific Concepts
Single forward pass approach

Grid-based detection

Anchor boxes concept

Transfer learning with pretrained weights

Real-time inference capabilities

Data Handling
CSV annotation management

Image loading and processing

Coordinate normalization

Random sampling techniques

Data shuffling importance

Setup Instructions
Prerequisites
bash
pip install ultralytics opencv-python
pip install pandas numpy matplotlib
pip install pillow scikit-learn
Kaggle API Setup
bash
# Upload kaggle.json token
from google.colab import files
files.upload()

# Configure Kaggle
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Download dataset
!kaggle datasets download -d alincijov/self-driving-cars
!unzip self-driving-cars.zip -d self-driving-cars/
Common Issues and Solutions
Issue	Solution
Kaggle token file not found	Rename token.txt to kaggle.json
draw object not defined	Create ImageDraw.Draw(image) object
Bounding box coordinate bug	Use xmin, ymin, xmax, ymax correctly
Image not displaying	Convert BGR to RGB for matplotlib
Missing class IDs	Use .get() method with fallback
Slow inference	Use smaller model (yolov8n)
Quick Fix for Common Errors
Draw Object Creation
python
# Fix for NameError: name 'draw' is not defined
image = Image.open(image_path)
draw = ImageDraw.Draw(image)  # Always create draw object
Coordinate Type Conversion
python
# Convert to integers for pixel positions
xmin = int(row['xmin'])
ymin = int(row['ymin'])
xmax = int(row['xmax'])
ymax = int(row['ymax'])
Color Channel Conversion
python
# OpenCV to matplotlib conversion
plot = cv2.cvtColor(plot, cv2.COLOR_BGR2RGB)
plt.imshow(plot)
Text Position Safety
python
# Prevent negative text position
text_y = max(ymin - 10, 0)
draw.text((xmin, text_y), class_name, fill='red')
Assignment Checklist
□ Dataset downloaded and extracted
□ CSV labels loaded successfully
□ Random image selection implemented
□ Bounding boxes drawn correctly
□ Class labels displayed on images
□ YOLOv8 model loaded
□ Inference run on test images
□ Results saved with annotations
□ Detection coordinates extracted
□ Confidence scores displayed
□ Multiple detections handled correctly
References
Ultralytics YOLOv8 Documentation: https://docs.ultralytics.com/

YOLO: Real-Time Object Detection: https://pjreddie.com/darknet/yolo/

Kaggle Self-Driving Cars Dataset: https://www.kaggle.com/datasets/alincijov/self-driving-cars

COCO Dataset Classes: https://cocodataset.org/#explore

Additional Resources
Model Sizes Comparison
Model	Size	Speed	mAP
YOLOv8n	3.2MB	Fastest	37.3
YOLOv8s	11.2MB	Fast	44.9
YOLOv8m	25.9MB	Moderate	50.2
YOLOv8l	43.7MB	Slow	52.9
YOLOv8x	68.4MB	Slowest	53.9
Key YOLO Parameters
Parameter	Description	Typical Value
conf	Confidence threshold	0.2-0.5
iou	NMS IoU threshold	0.3-0.7
epochs	Training iterations	50-300
batch	Batch size	8-64
imgsz	Input image size	640x640
Author
Jazib Faisal
PureLogics (AI Bootcamp Student)
Week 6 Day 3 - Object Detection with YOLO