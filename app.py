# -----------------------------------------------------------  
# Import all required libraries  
# -----------------------------------------------------------  
import streamlit as st  
import os  
import docx2txt  
import PyPDF2  
from sklearn.feature_extraction.text import TfidfVectorizer  
from sklearn.metrics.pairwise import cosine_similarity  
import re  
import nltk  
from nltk.corpus import stopwords  
import base64  
import pdfplumber
# Download NLTK stopwords  
nltk.download('stopwords')  

# -----------------------------------------------------------  
# Create an 'uploads' folder if it doesn't exist  
# -----------------------------------------------------------  
UPLOAD_FOLDER = "uploads"  
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  

# -----------------------------------------------------------  
# Functions to extract text from different file formats  
# -----------------------------------------------------------  
def extract_text_from_pdf(file):  
    text = ""  
    reader = PyPDF2.PdfReader(file)  
    for page in reader.pages:  
        text += page.extract_text() or ""  
    return text  

def extract_text_from_docx(file):  
    return docx2txt.process(file)  

def extract_text_from_txt(file):  
    return file.read().decode("utf-8")  

def extract_text(file, file_type):  
    if file_type == ".pdf":  
        return extract_text_from_pdf(file)  
    elif file_type == ".docx":  
        return extract_text_from_docx(file)  
    elif file_type == ".txt":  
        return extract_text_from_txt(file)  
    return ""  

# -----------------------------------------------------------  
# Function to clean and preprocess the text  
# -----------------------------------------------------------  
def preprocess_text(text):  
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)  
    text = text.lower()  
    stop_words = set(stopwords.words("english"))  
    words = text.split()  
    return " ".join([word for word in words if word not in stop_words])  

# -----------------------------------------------------------  
# Streamlit interface setup  
# -----------------------------------------------------------  
def set_bg_from_local(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-repeat: no-repeat;
            background-position: center;
        }}
        
        </style>
        """,
        unsafe_allow_html=True
    )

# Use your local image file
set_bg_from_local("resumebg1.png")
st.title("Resume Screening Agent")  
st.markdown(
    "<h4 style='font-size:22px; color:white;'>Upload resumes and enter a job description to find best matches.</h4>",
    unsafe_allow_html=True
)


job_description = st.text_area("Job Description", height=200)  
uploaded_files = st.file_uploader("Upload Resumes", accept_multiple_files=True, type=['pdf', 'docx', 'txt'])  
top_k = st.selectbox("Select how many top matches to display:", [3, 5, 10, 20])  

# -----------------------------------------------------------  
# Handle uploaded resumes and store content  
# -----------------------------------------------------------  
resume_names = []  
file_objects = {}  
resume_contents = {}  

if uploaded_files:  
    for uploaded_file in uploaded_files:  
        resume_names.append(uploaded_file.name)  
        file_content = uploaded_file.read()  
        resume_contents[uploaded_file.name] = file_content  
        file_objects[uploaded_file.name] = uploaded_file  
        with open(os.path.join(UPLOAD_FOLDER, uploaded_file.name), 'wb') as f:  
            f.write(file_content)  

# -----------------------------------------------------------  
# Button logic: perform matching when clicked  
# -----------------------------------------------------------  
if st.button(f"Top {top_k} Matching Resumes"):  
    if not uploaded_files or not job_description:  
        st.warning("Please upload resumes and enter a job description.")  
    else:  
        resumes = []  
        for name in resume_names:  
            file = file_objects[name]  
            file_type = os.path.splitext(name)[-1]  
            text = extract_text(file, file_type)  
            resumes.append(preprocess_text(text))  

        job_description_cleaned = preprocess_text(job_description)  
        vectorizer = TfidfVectorizer()  
        vectors = vectorizer.fit_transform([job_description_cleaned] + resumes)  
        similarity_scores = cosine_similarity(vectors[0], vectors[1:])[0]  

        sorted_indices = sorted(  
            range(len(similarity_scores)),  
            key=lambda i: similarity_scores[i],  
            reverse=True  
        )  

        # -----------------------------------------------------------  
        # Display the top matching resumes in a table  
        # -----------------------------------------------------------  
        st.subheader(f"Top {top_k} Matching Resumes")  

        table_html = """  
<table style='width:100%; border-collapse: collapse;'>  
<tr style='background-color: #333; color: #fff;'>  
<th style='padding: 10px;'>Resume Name</th>  
<th style='padding: 10px;'>Similarity Score (%)</th>  
<th style='padding: 10px;'>Download</th>  
</tr>  
"""  

        for idx in sorted_indices[:top_k]:  
            name = resume_names[idx]  
            score = round(similarity_scores[idx] * 100, 2)  
            encoded = base64.b64encode(resume_contents[name]).decode()  
            href = f'<a href="data:application/octet-stream;base64,{encoded}" download="{name}">Download</a>'  
            table_html += f"""  
<tr style='background-color: #222; color: #eee;'>  
<td style='padding: 10px;'>{name}</td>  
<td style='padding: 10px;'>{score}</td>  
<td style='padding: 10px;'>{href}</td>  
</tr>  
"""  

        table_html += "</table>"  
        st.markdown(table_html, unsafe_allow_html=True)  
from transformers import pipeline
import PyPDF2

@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_summarizer()

# ✅ BETTER PDF Text Extractor
def extract_text_from_pdf(uploaded_file):
    extracted_text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                extracted_text += text + "\n"
    return extracted_text

def split_text(text, max_chunk=1000):
    paragraphs = text.split('\n')
    chunks = []
    chunk = ""
    for para in paragraphs:
        if len(chunk) + len(para) <= max_chunk:
            chunk += para + " "
        else:
            chunks.append(chunk.strip())
            chunk = para + " "
    if chunk:
        chunks.append(chunk.strip())
    return chunks

def summarize_resume(text):
    chunks = split_text(text)
    summaries = [summarizer(chunk, max_length=120, min_length=30, do_sample=False)[0]['summary_text'] for chunk in chunks]
    return "\n\n".join(summaries)

# 🎨 Streamlit UI
st.set_page_config(page_title="AI ResumeMatching", page_icon="🧠")
st.title(" AI Resume Summarizer ")

uploaded_file = st.file_uploader("📤 Upload your resume (PDF only)", type=["pdf"])

if uploaded_file:
    resume_text = extract_text_from_pdf(uploaded_file)
    if not resume_text.strip():
        st.error("❌ No text could be extracted from this PDF. Try another file or use OCR.")
    else:
        st.success("✅ Resume uploaded and text extracted!")

        if st.button("✨ Generate AI Summary"):
            with st.spinner("Summarizing resume using local AI model..."):
                summary = summarize_resume(resume_text)
                st.subheader("📝 Resume Summary:")
                st.write(summary)  