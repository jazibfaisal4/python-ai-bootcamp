# Week 4 Day 4 - Auto Machine Learning & API Deployment

## Assignment Overview

This assignment consists of two main projects:

1. **Automated Machine Learning (AutoML)** using H2O
2. **API Deployment** using Flask and FastAPI


## Part 1: Automated Machine Learning (AutoML)

### Description
Implementation of H2O AutoML for automated model selection and hyperparameter optimization.

### Datasets Used
| Dataset | Task | Best Model | Performance |
|---------|------|------------|-------------|
| **California Housing** | Regression | Stacked Ensemble | R²: 0.8523, RMSE: 0.4417 |
| **Breast Cancer** | Classification | Stacked Ensemble | AUC: 0.99+ |

### Key Features
- Automated feature preprocessing
- Multiple model training (GBM, XGBoost, RF, DeepLearning)
- Hyperparameter optimization
- Stacked Ensemble for better performance
- Cross-validation (5-fold)
- Time-based model selection (300 seconds)

### Exercise Completed
- Loaded Diabetes dataset
- Applied H2O AutoML
- Displayed leaderboard
- Evaluated on test set
- Saved leaderboard as CSV

### Results
Dataset: Diabetes (Regression)
Best Model: StackedEnsemble_AllModels
R² Score: 0.5312
RMSE: 56.2422


---

## 🚀 Part 2: API Deployment (Flask + FastAPI)

### Description
Deployed a RandomForest model as a web API using Flask and FastAPI.

### Technologies Used
| Framework | Purpose | Port |
|-----------|---------|------|
| **Flask** | Simple API with HTML form | 5000 |
| **FastAPI** | Modern API with auto-documentation | 8000 |

### Endpoints

#### Flask API (Port 5000)
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API documentation |
| `/form` | GET | HTML form interface |
| `/predict` | POST | Prediction endpoint |
| `/health` | GET | Health check |

#### FastAPI API (Port 8000)
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/docs` | GET | Interactive Swagger docs |
| `/health` | GET | Health check |
| `/predict` | POST | Prediction endpoint |
| `/dashboard` | GET | Performance dashboard |

---

## Exercise: Rate Limiting & Monitoring

### Features Implemented
1. **Rate Limiting**
   - Maximum 5 requests per minute
   - Client IP-based tracking
   - Returns 429 status code when limit exceeded

2. **Performance Tracking**
   - Response time measurement
   - Success/Failure tracking
   - Prediction distribution monitoring

3. **Dashboard**
   - Model information display
   - Performance metrics
   - Recent predictions log

4. **Custom Logging**
   - Input/Output tracking
   - Timestamp logging
   - Response time monitoring

---

## Testing

### Using Postman
```json
# Prediction Request
POST http://127.0.0.1:8000/predict
Content-Type: application/json

{
    "features": [5.1, 3.5, 1.4, 0.2]
}

# Response
{
    "prediction": [0],
    "probability": [[1.0, 0.0, 0.0]],
    "predicted_species": "Setosa"
}
Using Python
python
import requests

# Prediction
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"features": [5.1, 3.5, 1.4, 0.2]}
)
print(response.json())

# Dashboard
response = requests.get("http://127.0.0.1:8000/dashboard")
print(response.json())
Key Learnings
AutoML
☑ Understanding automated ML workflows
☑ Model selection and evaluation
☑ Stacked Ensembles
☑ Cross-validation techniques
☑ Performance metrics (R², RMSE, Accuracy)
API Deployment
☑ Flask vs FastAPI frameworks
☑ RESTful API design
☑ Request/Response handling
☑ Error handling
☑ Rate limiting
☑ Performance monitoring
☑ Model serialization (pickle)
Setup Instructions
Prerequisites
# Required libraries
pip install flask fastapi uvicorn scikit-learn numpy pandas python-multipart
pip install h2o requests nest-asyncio

Screenshots
Postman Testing
Test	Method	URL	Status
Dashboard	GET	/dashboard	200 OK
Prediction	POST	/predict	200 OK
Health	GET	/health	200 OK
Rate Limit	POST	/predict (6th request)	429 Too Many

Thread(target=run_server, daemon=True).start()
Assignment Checklist
☑ AutoML notebook completed
☑ Flask API deployed
☑ FastAPI deployed
☑ Rate limiting implemented
☑ Performance tracking added
☑ Dashboard endpoint created
☑ Custom logging system added
☑ All TODOs completed
☑ Postman testing done
☑ VSCode errors fixed
References
H2O AutoML Documentation

Flask Documentation

FastAPI Documentation

Scikit-learn Documentation

👨‍💻 Author
Jazib Faisal
PureLogics(AI Bootcamp Student)
Week 4 Day 4 Assignment
