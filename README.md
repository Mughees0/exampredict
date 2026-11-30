# ExamPredict

Intelligent Student Performance Prediction
and Early Warning System.

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Framework](https://img.shields.io/badge/Flask-Backend-green)

## Overview

ExamPredict is a full-stack educational machine learning
application that predicts student examination scores,
compares regression models and generates rule-based
academic support suggestions.

The application uses a synthetic dataset containing
80,000 student records and 31 attributes.

## Features

- Student examination score prediction
- Linear Regression
- Random Forest Regression
- Side-by-side model comparison
- Configurable academic risk thresholds
- Rule-based study recommendations
- SQLite prediction history
- Interactive analytical dashboard
- Dataset exploration
- Model evaluation reports
- Automated testing

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, Bootstrap 5, JavaScript |
| Templates | Jinja |
| Visualization | Chart.js, Matplotlib |
| Backend | Flask |
| Database | SQLite |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Testing | unittest |

## Dataset

Student Habits and Academic Performance Dataset:

https://www.kaggle.com/datasets/aryan208/student-habits-and-academic-performance-dataset

The dataset contains synthetic student records.

The prediction target is `exam_score`.

Student identifiers and derived dropout risk labels
are excluded from predictive inputs.

## Research Methodology

The dataset is divided into three independent splits:

| Split | Percentage | Records |
|---|---:|---:|
| Training | 70% | 56,000 |
| Validation | 15% | 12,000 |
| Testing | 15% | 12,000 |

Preprocessing parameters are fitted exclusively
using training records.

Validation records are used for hyperparameter tuning.
Test records are reserved for final evaluation.

## Final Model Evaluation

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy Regressor | 9.5896 | 11.6045 | -0.00002 |
| GPA-only Regression | 3.2122 | 4.1964 | 0.86923 |
| Linear Regression | 3.2130 | 4.1971 | 0.86918 |
| Random Forest | 3.2431 | 4.1788 | 0.87032 |
| Linear without GPA | 8.5492 | 10.4489 | 0.18923 |
| Forest without GPA | 8.5612 | 10.4985 | 0.18151 |

The selected Random Forest configuration uses:

- 100 estimators
- Maximum depth of 10
- Minimum samples per leaf of 5
- Random state of 42

## Installation

Clone the project repository and enter its directory.

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The development environment was tested using Python 3.14.4.
Compatibility with earlier Python versions depends on
the pinned dependencies.

## Reproduce the Machine Learning Pipeline

Download and extract the original dataset.

Place the CSV file inside `data/raw/`.

### Clean the dataset

```bash
python -m ml.cleaning \
data/raw/enhanced_student_habits_performance_dataset.csv \
data/processed/students_cleaned.csv
```

### Generate dataset splits

```bash
python -m ml.splitting \
data/processed/students_cleaned.csv \
data/processed/splits
```

### Generate exploratory analysis

```bash
python -m ml.analysis \
data/processed/splits/train.csv \
reports/eda
```

### Train Linear Regression models

```bash
python -m ml.train \
data/processed/splits/train.csv \
data/processed/splits/validation.csv
```

### Train Random Forest models

```bash
python -m ml.random_forest \
data/processed/splits/train.csv \
data/processed/splits/validation.csv
```

### Evaluate frozen models

```bash
python -m ml.final_evaluation \
data/processed/splits/test.csv

python -m ml.risk_evaluation
```

## Run the Application

```bash
python run.py
```

Open:

http://127.0.0.1:5000

## Configure Academic Risk Thresholds

The default academic risk categories are:

| Predicted score | Risk |
|---|---|
| Below 60 | High |
| 60 to below 80 | Moderate |
| 80 to 100 | Low |

Custom thresholds can be provided at startup:

```bash
EXAMPREDICT_RISK_HIGH_THRESHOLD=50 \
EXAMPREDICT_RISK_LOW_THRESHOLD=75 \
python run.py
```

## REST API

| Method | Endpoint |
|---|---|
| POST | /api/predict |
| POST | /api/compare |
| GET | /api/history |
| GET | /api/metrics |
| GET | /api/dataset |
| GET | /api/features |
| GET | /api/health |
| GET | /api/info |

## Automated Tests

```bash
python -m unittest discover -s tests -v
```

## Scientific Limitations

- The dataset is synthetic.
- Previous GPA may contain target leakage.
- Predictive performance decreases substantially
  when GPA is excluded.
- Lower-performing students are underrepresented.
- Academic risk thresholds are not scientifically
  validated clinical or educational classifications.
- Recommendations are rule-based rather than
  experimentally established causal interventions.
- Academic risk does not represent verified dropout risk.

## Intended Use

ExamPredict is an academic research demonstration.

It is not validated for real-world student assessment
or automated decisions affecting students.

The application is intended for local use and does
not currently implement authentication or authorization.

Use only trusted, locally generated Joblib model files.

## Academic Early Warning Evaluation

The early warning system was evaluated on 12,000
reserved synthetic student records.

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| High-risk precision | 75.00% | 67.32% |
| High-risk recall | 42.65% | 50.49% |
| High-risk F1 | 0.5438 | 0.5770 |
| High-risk false-negative rate | 57.35% | 49.51% |
| High/moderate risk recall | 84.50% | 83.38% |

Only 1.7% of test records belonged to the high-risk
category. Consequently, high overall accuracy does
not establish reliable high-risk student detection.

The results demonstrate the importance of evaluating
precision, recall, class imbalance and potential
target leakage alongside regression accuracy.

The system remains an experimental educational
research demonstration.