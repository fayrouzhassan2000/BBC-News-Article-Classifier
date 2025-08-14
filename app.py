import streamlit as st
import pickle
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import string
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Downloading stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
nltk.download('wordnet', quiet=True)
lemmatizer = WordNetLemmatizer()

# Loading model,vectorizer,label_encoder
with open(r"model.pkl", "rb") as f:
    lr_model = pickle.load(f)

with open(r"vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
    
with open(r"label_encoder.pkl", "rb") as f:
    le = pickle.load(f)


# loading maps
with open(r"label_maps.pkl", "rb") as f:
    maps = pickle.load(f)
    label2id = maps["label2id"]
    id2label = maps["id2label"]

# 2) Load DistilBERT model
# -----------------------
bert_model = DistilBertForSequenceClassification.from_pretrained(r"distilbert_model")
bert_tokenizer = DistilBertTokenizerFast.from_pretrained(r"distilbert_model")

# Set device (CPU or GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_model.to(device)
bert_model.eval()


# Cleaning function
def clean_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Remove stopwords + Lemmatization
    words = [lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words]
    return " ".join(words)

# Logistic Regression pediction
def predict_with_lr(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = lr_model.predict(vec)[0]
    label = le.inverse_transform([pred])[0]
    prob = lr_model.predict_proba(vec).max()
    return label, prob

# BERT Prediction
def predict_with_bert(text):
    inputs = {k:v.to(device) for k,v in bert_tokenizer(text, return_tensors="pt", truncation=True, padding=True).items()}
    with torch.no_grad():
        outputs = bert_model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()
    return id2label.get(pred, f"label_{pred}"), confidence

#Streamlit UI
st.set_page_config(page_title="BBC News Category Predictor", page_icon="📰", layout="centered")

st.markdown(
    """
    <style>
    .main {
        background-color: #f9f9f9;
        padding: 20px;
        border-radius: 12px;
    }
    .stTextArea textarea {
        font-size: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📰 BBC News Category Predictor")
st.write("Paste an article or text snippet below to classify it into **Business, Entertainment, Politics, Sport, or Tech**.")

user_input = st.text_area("✏️ Enter Text:", height=200, placeholder="Type or paste the news article here...")

col1, col2 = st.columns(2)

with col1:
    if st.button("🔍 Predict with Logistic Regression"):
        if user_input.strip():
            label, conf = predict_with_lr(user_input)
            st.success(f"**Classification:** {label}\n\n**Confidence:** {conf:.2f}")

with col2:
    if st.button("🤖 Predict with DistilBERT"):
        if user_input.strip():
            label, conf = predict_with_bert(user_input)
            st.success(f"**Classification:** {label}\n\n**Confidence:** {conf:.2f}")
