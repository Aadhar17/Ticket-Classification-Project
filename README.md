# Support Ticket Classification & Prioritization

## Overview

This project focuses on automating customer support ticket classification using Natural Language Processing (NLP) and Machine Learning.

The goal is to build a system that can analyze support ticket text and automatically classify tickets into predefined categories, helping support teams reduce manual effort and improve operational efficiency.

This project was completed as part of the Future Interns Machine Learning Internship Program.

---

## Problem Statement

Customer support teams receive a large number of tickets every day. Manually categorizing these tickets can be time-consuming and inefficient.

The objective of this project is to:

* Process raw support ticket text
* Extract meaningful textual features
* Train machine learning models for ticket classification
* Evaluate model performance
* Analyze dataset quality and predictive capability

---

## Dataset

Dataset: Customer Support Ticket Dataset

Total Records: 8,469

Target Variables:

* Ticket Type

  * Billing Inquiry
  * Cancellation Request
  * Product Inquiry
  * Refund Request
  * Technical Issue

* Ticket Priority

  * Low
  * Medium
  * High
  * Critical

Features Used:

* Ticket Subject
* Ticket Description

---

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

Performed:

* Dataset inspection
* Missing value analysis
* Class distribution analysis
* Text quality inspection
* Feature exploration

### 2. Text Preprocessing

Implemented:

* Lowercase conversion
* Punctuation removal
* Digit removal
* Tokenization
* Stopword removal
* Lemmatization

Example:

Raw Text:

"I'm having an issue with my product. Please assist."

Processed Text:

"issue product please assist"

### 3. Feature Engineering

Used TF-IDF (Term Frequency-Inverse Document Frequency) to convert textual data into numerical feature vectors.

Resulting Feature Matrix:

* Samples: 8,469
* Features: 5,989

### 4. Model Training

Models Evaluated:

1. Logistic Regression
2. Multinomial Naive Bayes

### 5. Model Evaluation

Metrics Used:

* Accuracy
* Precision
* Recall
* F1 Score
* Classification Report

---

## Results

### Ticket Type Classification

#### Logistic Regression

Accuracy: ~20%

#### Multinomial Naive Bayes

Accuracy: ~26%

### Key Observation

The dataset exhibited weak correlation between ticket text and ticket categories.

Further analysis showed that ticket subjects and ticket types were nearly uniformly distributed, limiting the predictive power of text-based models.

This project highlights an important machine learning lesson:

> Model performance depends heavily on data quality and feature-label relationships.

---

## Technologies Used

* Python
* Pandas
* NumPy
* NLTK
* Scikit-Learn
* Joblib
* Jupyter Notebook

---

## Project Structure

```text
Support-Ticket-Classification/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   └── 03_Model_Training.ipynb
│
├── models/
│   ├── naive_bayes_classifier.pkl
│   └── tfidf_vectorizer.pkl
│
├── src/
│   └── predict.py
│
├── requirements.txt
└── README.md
```

---

## Running the Project

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Prediction Script

```bash
python3 src/predict.py
```

---

## Example Prediction

Input:

```text
I cannot connect to my WiFi network and the internet keeps disconnecting.
```

Output:

```text
Technical Issue
```

(Note: Actual predictions depend on the trained model.)

---

## Key Learnings

Through this project, I gained practical experience in:

* Natural Language Processing (NLP)
* Text Cleaning and Preprocessing
* Tokenization and Lemmatization
* TF-IDF Vectorization
* Machine Learning Classification
* Model Evaluation
* Error Analysis
* Dataset Diagnostics

---

## Future Improvements

Potential enhancements include:

* Using higher-quality support ticket datasets
* Implementing Word Embeddings (Word2Vec/FastText)
* Fine-tuning Transformer Models (BERT)
* Building a web-based prediction interface
* Deploying the model using Flask or Streamlit

---

## Author

Aadhar Sofat

Future Interns Machine Learning Internship Project
