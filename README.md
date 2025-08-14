# BBC News Article Classifier

## Overview
This project is a text classification  for BBC News articles. The dataset contains 2,225 articles labeled into 5 categories: business, entertainment, politics, sport, and tech.  

The project includes:
- **Baseline model**: Logistic Regression with TF-IDF features.  
- **NLP model**: DistilBERT fine-tuned on the dataset.  
- **Streamlit app**: Allows users to input text and get predicted category with confidence score.  
- **Ethics reflection**: Potential biases, misclassification risks, and mitigation strategies.

## Folder Structure

assignment3/
│
├── bbc/                     # Folder downloaded from Kaggle: "https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification"
├── assignment.ipynb         # Jupyter notebook with preprocessing, models, results, and ethics
├── app.py                   # Streamlit app
├── model.pkl                # Trained Logistic Regression model
├── vectorizer.pkl           # TF-IDF vectorizer
├── label_encoder.pkl        # LabelEncoder for baseline model
├── label_maps.pkl           # Mapping between labels and IDs
├── distilbert_model/        # Saved fine-tuned DistilBERT model
├── text.csv                 # CSV file after processing the bbC folder
└── README.md                # This file


## How to Run

### 1. Run the Notebook
1. Open `assignment.ipynb` in Jupyter or Google Colab.  
2. Make sure all pickle files and the DistilBERT folder are in the same directory.  
3. Run all cells sequentially to reproduce preprocessing, training, evaluation, and comparison results.

### 2. Run the Streamlit App
1. Open a terminal in the project folder.  
2. Install dependencies (see below).  
3. Run the app:  streamlit run app.py
-A web interface will open in your browser. Enter text to get predictions from either the Baseline or DistilBERT model.

## Dependencies 
- Python 3.10+
- streamlit
- torch
- transformers
- datasets
- scikit-learn
- nltk
- pandas
- matplotlib
- seaborn
- tqdm

* installastion command 
pip install streamlit torch transformers datasets scikit-learn nltk pandas matplotlib seaborn tqdm
___________________________________________________-
Open the Streamlit app.
-----------------------------
Try paste a BBC news article in the text box.
Click Predict with Logistic Regression or Predict with DistilBERT.
The predicted category and confidence score will be displayed.
