# TruthLens-Fake-News-Detection
# Project Overview

In today’s digital world, news spreads rapidly through social media and online platforms. Unfortunately, misinformation and fake news also spread just as fast, influencing public opinion and sometimes causing panic or harm. Manual verification of every news article is time-consuming and impractical.

This project aims to solve this problem by building an automated Fake News Detection System using Machine Learning and Natural Language Processing (NLP).
The system analyzes news content and predicts whether the given news is Real or Fake based on patterns learned from previously labeled data.

# Objectives

To automatically identify fake and real news articles

To reduce the spread of misinformation

To apply Machine Learning and NLP techniques in a real-world problem

To provide a simple interface for testing news content
# Technologies Used

Programming Language: Python

Libraries & Frameworks:

NumPy

Pandas

Scikit-learn

NLTK / spaCy (for NLP)

Machine Learning Algorithms:

Logistic Regression / Naive Bayes (or whichever you used)

Dataset: Labeled dataset containing real and fake news articles
# How the System Works

1.The dataset containing real and fake news is loaded.

2.Text data is cleaned and preprocessed (removing stopwords, punctuation, etc.).

3.Feature extraction is performed using techniques like TF-IDF.

4.A machine learning model is trained on the processed data.

5.The trained model predicts whether new input news is Real or Fake.
# Project Structure 

Fake-News-Detection/
│

├── .devcontainer/

│ └── devcontainer.json
│

├── .ipynb_checkpoints/

│ ├── Fake_News-checkpoint.ipynb

│ ├── app-checkpoint.py

│ └── fake-checkpoint.pdf
│

├── Datasets/

│ ├── Fake.csv

│ └── True.csv
│

├── src/

│ ├── Fake_News.ipynb

│ ├── app.py

│ ├── fake.pdf

│ ├── model.pkl

│ └── vectorizer.pkl
│
├── README.md

└── requirements.txt
# How the System Works

Dataset Loading

Fake.csv and True.csv are used for training.

Text Preprocessing (NLP)

Tokenization

Stopword removal

Text cleaning
(Using NLTK / spaCy)

Feature Extraction

TF-IDF converts text into numerical vectors.

Model Training

A machine learning classifier is trained on the extracted features.

Prediction

The trained model predicts whether the news is Fake or Real.
# How to Run the Project on Your System
Step 1: Install Python
Ensure Python 3.7 or higher is installed.
python --version

Step 2: Clone the Repository
git clone https://github.com/your-username/Fake-News-Detection.git
cd Fake-News-Detection

Step 3: Install Required Libraries
pip install -r requirements.txt

Step 4: Navigate to Source Folder
cd src

Step 5: Run the Application
python app.py

Step 6: Provide Input
Enter a news article or content when prompted

The system will output:

Fake News ❌

Real News ✅

# Interface and Result
<img width="1661" height="807" alt="image" src="https://github.com/user-attachments/assets/099a0821-ccb3-495d-9dfa-3616adf93ec6" />
<img width="1628" height="835" alt="image" src="https://github.com/user-attachments/assets/5b2423db-21b8-4d5a-92da-1eaf878d5c2c" />



# Future Scope

URL-based fake news detection

Deep learning models (LSTM, BERT)

Multilingual news support

Web-based or mobile interface

Real-time news verification using APIs.

# Notes
model.pkl → Trained machine learning model

vectorizer.pkl → TF-IDF vectorizer used during training

Fake_News.ipynb → Notebook used for experimentation and training

# License
This project is developed for educational purposes only.

