# Product Review Sentiment Classifier

## AI & ML Internship Project

---

# Project Information

| Field                | Details                             |
| -------------------- | ----------------------------------- |
| Intern Name          | Bisma Imran                         |
| Domain               | Artificial Intelligence             |
| Task Title           | Product Review Sentiment Classifier |
| Task ID              | AI-1                                |
| Development Platform | Google Colab                        |
| Programming Language | Python                              |

---

# Project Overview

This project is an AI-powered sentiment analysis system developed as part of an AI & ML internship task. The purpose of this project is to automatically analyze customer product reviews and classify them into sentiment categories using Natural Language Processing (NLP) and transformer-based deep learning models.

The system processes large-scale customer feedback efficiently and predicts whether a review expresses a Positive, Negative, or Neutral sentiment. The project also includes advanced AI features such as transformer fine-tuning, real-time prediction API, visualization dashboards, and aspect-based sentiment analysis.

---

# Problem Statement

E-commerce platforms receive thousands of customer reviews daily. Manually analyzing these reviews is time-consuming and inefficient. Businesses need an automated AI system capable of understanding customer feedback and identifying customer sentiment accurately.

This project solves this problem by building a transformer-based sentiment classification pipeline that can process large batches of reviews automatically and generate sentiment predictions with confidence scores.

---

# Project Objectives

The main objectives of this project are:

- Build an automated sentiment analysis system
- Classify customer reviews into Positive, Negative, and Neutral sentiments
- Use transformer-based NLP models
- Process at least 1000+ customer reviews efficiently
- Generate prediction confidence scores
- Evaluate model performance using machine learning metrics
- Export results into CSV format
- Fine-tune transformer model for improved performance
- Develop a real-time prediction API
- Implement aspect-based sentiment analysis

---

# Technologies and Libraries Used

## Programming Language

- Python

## Development Environment

- Google Colab

## Libraries

- Pandas
- NumPy
- Matplotlib
- Seaborn
- HuggingFace Transformers
- HuggingFace Datasets
- Scikit-learn
- Gradio

---

# Dataset Information

## Dataset Used

Amazon Polarity Dataset from HuggingFace.

Dataset Link:
https://huggingface.co/datasets/amazon_polarity

---

## Dataset Features

| Column  | Description          |
| ------- | -------------------- |
| label   | Sentiment label      |
| title   | Review title         |
| content | Customer review text |

---

## Label Mapping

| Original Label | Sentiment |
| -------------- | --------- |
| 0              | Negative  |
| 1              | Positive  |

Neutral sentiment was generated using confidence threshold logic.

---

# Data Preprocessing

The following preprocessing steps were performed:

- Dataset loading using HuggingFace datasets
- Random shuffling of data
- Selection of training and testing subsets
- Label mapping
- Missing value handling
- Review length analysis

---

# Exploratory Data Analysis (EDA)

Several visualizations were created to analyze customer reviews and sentiment distribution.

## Visualizations Included

- Sentiment distribution count plot
- Sentiment percentage pie chart
- Review length histogram
- Evaluation score visualization

These visualizations help understand review patterns and dataset characteristics.

---

# Transformer-Based Sentiment Analysis

## Model Used

The project uses a pre-trained transformer model:

`distilbert-base-uncased-finetuned-sst-2-english`

This model was selected because of:

- High NLP performance
- Fast inference speed
- Efficient transformer architecture
- Strong sentiment classification capability

---

# Batch Processing

The project processes more than 1000 customer reviews efficiently using batch inference techniques.

Efficient batch processing was implemented using:

```python
classifier(reviews, batch_size=32)
```

This avoids inefficient row-by-row processing.

---

# Neutral Sentiment Logic

The original transformer model predicts only:

- POSITIVE
- NEGATIVE

To support internship requirements, a custom Neutral sentiment logic was implemented using confidence score thresholds.

If prediction confidence is lower than 0.60, the review is classified as Neutral.

---

# Model Evaluation

The model performance was evaluated using:

- Accuracy Score
- F1 Score

---

## Evaluation Results

| Metric   | Score  |
| -------- | ------ |
| Accuracy | 88.1%  |
| F1 Score | 88.08% |

The evaluation results indicate strong sentiment classification performance using transformer-based NLP techniques.

---

# Fine-Tuning Transformer Model

The DistilBERT transformer model was fine-tuned on Amazon review data to improve classification performance specifically for e-commerce reviews.

Fine-tuning included:

- Tokenization
- Dataset encoding
- Training configuration
- Model training using HuggingFace Trainer API

---

# Real-Time Sentiment Prediction API

A real-time AI prediction interface was developed using Gradio.

Features:

- User enters customer review
- Model predicts sentiment instantly
- Confidence score displayed
- Interactive web-based interface

---

# Aspect-Based Sentiment Analysis

Aspect-based sentiment analysis was implemented to analyze sentiments related to specific aspects such as:

- Delivery
- Quality
- Price
- Customer Service

Example:

| Aspect   | Sentiment |
| -------- | --------- |
| Delivery | Positive  |
| Quality  | Negative  |

This feature provides more detailed customer feedback analysis.

---

# Output Files

The project generates the following outputs:

| File                   | Description                     |
| ---------------------- | ------------------------------- |
| output_predictions.csv | Final prediction results        |
| requirements.txt       | Project dependencies            |
| README.md              | Project documentation           |
| .ipynb Notebook        | Complete project implementation |

---

# Project Workflow

The overall workflow of the project is:

1. Dataset Loading
2. Data Preprocessing
3. Exploratory Data Analysis
4. Transformer Model Loading
5. Batch Sentiment Prediction
6. Confidence Score Generation
7. Neutral Sentiment Logic
8. Model Evaluation
9. Fine-Tuning
10. Real-Time API Development
11. Aspect-Based Sentiment Analysis
12. CSV Export

---

# How to Run the Project

## Step 1

Open the notebook in Google Colab.

---

## Step 2

Install required libraries:

```python
!pip install transformers datasets accelerate evaluate scikit-learn gradio matplotlib seaborn
```

---

## Step 3

Run all notebook cells sequentially from top to bottom.

---

## Step 4

Download generated CSV outputs and prediction results.

---

# Project Structure

```text
Project Folder
│
├── AI_Internship_Sentiment_Analysis.ipynb
├── output_predictions.csv
├── requirements.txt
├── README.md
├── screenshots/
```

---

# Project Screenshots

## Dataset Loading

### Dataset Successfully Loaded

Shows successful loading of the Amazon Polarity dataset using HuggingFace datasets library.

![Dataset Loading](screenshots/dataset_loading_output.png)

---

## Dataset Preview

### Dataset Sample Preview

Displays sample customer reviews and sentiment labels from the dataset.

![Dataset Preview](screenshots/dataset_sample_preview.png)

---

# Exploratory Data Analysis

## Sentiment Distribution Count Plot

Visualization showing the distribution of Positive and Negative customer reviews.

![Sentiment Distribution](screenshots/sentimet_distribution_count_plot.png)

---

## Sentiment Percentage Pie Chart

Pie chart representation of sentiment percentages in the dataset.

![Sentiment Pie Chart](screenshots/sentiment_pie_chart.png)

---

## Review Length Distribution Graph

Histogram visualization showing review length distribution across customer reviews.

![Review Length Distribution](screenshots/review_length_distribution_graph.png)

---

# Transformer-Based Sentiment Analysis

## Transformer Prediction Output

Shows sentiment predictions generated using the HuggingFace DistilBERT transformer model.

![Transformer Prediction Output](screenshots/transformer_prediction_output.png)

---

## Neutral Sentiment Logic Output

Demonstrates custom neutral sentiment classification using confidence thresholds.

![Neutral Sentiment Output](screenshots/neutral_sentiment_output.png)

---

# Model Evaluation

## Accuracy and F1-Score Results

Displays final evaluation metrics of the sentiment analysis model.

![Accuracy and F1 Score](screenshots/accuracy_f1score_results.png)

---

## Evaluation Graph

Bar chart visualization comparing Accuracy and F1-score performance.

![Evaluation Graph](screenshots/evaluation_graph.png)

---

# CSV Export

## CSV Export Success

Shows successful export of prediction results into CSV format.

![CSV Export](screenshots/csv_export_success.png)

---

# Fine-Tuning Transformer Model

## Fine-Tuning Training Output

Displays transformer training process and training progress during model fine-tuning.

![Fine-Tuning Training](screenshots/fine_tuning_training_output.png)

---

## Fine-Tuning Evaluation Output

Shows evaluation results after transformer fine-tuning.

![Fine-Tuning Evaluation](screenshots/fine_tuning_evaluation_output.png)

---

# Real-Time Sentiment Prediction API

## Real-Time API Interface

Interactive Gradio-based interface for live sentiment prediction.

![Real-Time API Interface](screenshots/real_time_api_interface.png)

---

## API Prediction Example

Example showing sentiment prediction output from the real-time API.

![API Prediction Example](screenshots/api_prediction_example.png)

---

# Aspect-Based Sentiment Analysis

## Aspect-Based Sentiment Analysis Output

Shows sentiment analysis for specific review aspects such as delivery, quality, and price.

![Aspect-Based Sentiment Analysis](screenshots/aspect_based_sentiment_analysis_output.png)

---

# Conclusion

This project demonstrates the practical implementation of Natural Language Processing and transformer-based deep learning for sentiment analysis. The system efficiently processes large-scale customer reviews, performs accurate sentiment classification, and provides advanced AI features such as transformer fine-tuning, real-time APIs, and aspect-based sentiment analysis.

The project successfully fulfills all internship requirements and demonstrates real-world AI engineering workflow implementation.

---

# Author

## Bisma Imran

AI & ML Internship Project

---
