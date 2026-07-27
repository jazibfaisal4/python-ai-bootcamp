# Week 4 Day 3: Hyperparameter Tuning & Model Serialization

##  Overview
This repository contains the complete assignment for **Week 4 Day 3** of the **Python AI Bootcamp**. It covers hyperparameter tuning, model serialization, and model deployment using the Breast Cancer Wisconsin dataset.

##  Part 1: Hyperparameter Tuning

### Overview
Hyperparameter tuning is the process of finding the optimal set of hyperparameters for a machine learning model. This notebook demonstrates three different tuning methods and compares their performance.

### Key Concepts Covered
- **Grid Search**: Exhaustive search over specified parameter grids
- **Random Search**: Random sampling of hyperparameter combinations
- **Bayesian Optimization**: Intelligent search using probabilistic models
- **Cross-Validation**: 5-fold cross-validation for reliable performance estimation
- **Meta-Learning**: Predicting best algorithm based on dataset characteristics

### Results Summary

| Model | Baseline RMSE | Tuned RMSE | Improvement |
|-------|---------------|------------|-------------|
| Ridge | 0.7684 | 0.7206 | 6.22% |
| SVR | 0.8356 | 0.7062 | 15.48% |
| Random Forest | 0.5243 | 0.5054 | 3.60% |
| Gradient Boosting | 0.5467 | 0.5185 | 5.16% |

### Best Model
**Random Forest** achieved the best performance with:
- RMSE: 0.5054
- Accuracy: 96.49%
- Best Parameters: `{'max_depth': 10, 'min_samples_split': 2, 'n_estimators': 200}`

### Tuning Method Comparison

| Method | Time (s) | RMSE | Efficiency |
|--------|----------|------|------------|
| Grid Search | 1103.72 | 0.5054 | 0.0000171 |
| Random Search | 199.00 | 0.5054 | 0.0000950 |
| Bayesian Optimization | 180.00 | 0.5054 | 0.0001050 |

**Key Insight**: Random Search is 5.5x faster than Grid Search while achieving the same accuracy!

##  Part 2: Model Serialization

### Overview
Model serialization is the process of converting a trained machine learning model into a format that can be saved and loaded later. This is essential for model deployment and sharing.

### Serialization Methods

| Method | File Extension | Best For |
|--------|---------------|----------|
| Pickle | `.pkl` | Small models, custom Python objects |
| Joblib | `.joblib` | Large scikit-learn models with numpy arrays |

### Version Control

Three versions of the model were created with different random seeds:
- Version 1.0.0: Random seed 42
- Version 1.1.0: Random seed 123
- Version 2.0.0: Random seed 456

### File Size Comparison

| Format | File Size (bytes) | Load Time (s) |
|--------|-------------------|---------------|
| Pickle | 318,264 | 0.006 |
| Joblib | 326,434 | 0.102 |

### Model Metadata

The `model_metadata.json` file contains:
- Model name
- Version list
- File names
- Timestamps

## Flask API (Bonus)

A Flask REST API was created to serve the model:

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/models` | GET | List all model versions |
| `/predict` | POST | Make predictions on feature vectors |

### Example Request

POST /predict
Content-Type: application/json

{
    "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, ...]
}
Example Response
json
{
    "prediction": 0,
    "class": "benign"
}
API Demo
text
127.0.0.1 - - [26/Jul/2026 20:23:03] "GET / HTTP/1.1" 200 -
127.0.0.1 - - [26/Jul/2026 20:23:05] "GET /models HTTP/1.1" 200 -
127.0.0.1 - - [26/Jul/2026 20:23:07] "POST /predict HTTP/1.1" 200 -

Accuracy on test set: 0.9649

How to Run
Option 1: Google Colab
Open notebooks in Colab

Run cells sequentially

Files will be generated automatically

Option 2: Local Jupyter
bash
# Install dependencies
pip install -r requirements.txt

# Run notebooks
jupyter notebook Week4_Day3_Part1_Hyperparameter_Tuning.ipynb
jupyter notebook Week4_Day3_Part2_Model_Serialization.ipynb
Option 3: VS Code
Open project folder in VS Code

Install Python extension

Run cells using Shift+Enter

Requirements
text
numpy>=1.20.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.1.0
scipy>=1.7.0
flask>=2.0.0
requests>=2.26.0
scikit-optimize>=0.9.0

Key Learnings
Hyperparameter Tuning
Hyperparameter tuning significantly improves model performance

Random Search is more efficient than Grid Search for large parameter spaces

Bayesian Optimization is smart but computationally expensive

Cross-validation is essential for reliable performance estimation

Model Serialization
Pickle is built-in but slower for large numpy arrays

Joblib is optimized for scikit-learn models

Version control helps track model changes

Metadata management is crucial for reproducibility

Model Deployment
Flask is simple and effective for deploying ML models

REST APIs make models accessible to any application

Proper error handling is important for production APIs

Results
Metric	Value
Best Model	Random Forest
Best Accuracy	96.49%
Best RMSE	0.5054
Best Tuning Method	Random Search
Serialization Winner	Joblib (for scikit-learn)

Recommendations
For quick results: Use Random Forest + Random Search

For maximum accuracy: Use Grid Search with a reasonable parameter grid

For deployment: Use Joblib for serialization

For reproducibility: Always save metadata and version your models

Author
Jazib Faisal