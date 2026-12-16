# 📚 DocuMind AI – Intelligent Document Question Answering System

## 📌 Project Overview

DocuMind AI is an AI-powered document question-answering system built using Retrieval-Augmented Generation (RAG).

Users can upload multiple PDF documents and ask questions about their content. The system retrieves relevant information from the uploaded documents and generates answers using Google Gemini AI, along with source citations.

## ✨ Features

- Upload multiple PDF documents.
- Extract text from PDF pages.
- Split documents into manageable chunks.
- Generate semantic embeddings.
- Store document vectors using ChromaDB.
- Perform semantic search and keyword search.
- Combine search results using Reciprocal Rank Fusion (RRF).
- Generate answers using Google Gemini AI.
- Display source PDF filenames and page numbers.
- Maintain chat history during the application session.
- Handle duplicate and invalid PDF uploads.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Frontend:** Streamlit
- **LLM:** Google Gemini AI
- **Vector Database:** ChromaDB
- **Embeddings:** Sentence Transformers (all-MiniLM-L6-v2)
- **PDF Processing:** PyPDF
- **Text Chunking:** LangChain Text Splitters
- **Keyword Search:** BM25
- **Retrieval Technique:** Hybrid Search and Reciprocal Rank Fusion

## ⚙️ Project Workflow

1. Upload PDF documents.
2. Extract text from PDF pages.
3. Split extracted text into chunks.
4. Generate vector embeddings.
5. Store embeddings and metadata in ChromaDB.
6. Retrieve relevant chunks using semantic and keyword search.
7. Combine rankings using Reciprocal Rank Fusion.
8. Send retrieved context to Gemini AI.
9. Generate answers with source citations.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RAG_Document_QA
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the API key

Create a `.env` file in the project folder:

```env
GEMINI_API_KEY=your_api_key_here
```

Never upload your actual API key to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

## 📂 Project Structure

```text
RAG_Document_QA/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── documents/
├── src/
├── vector_db/
└── venv/
```

## 🔍 Example Use Cases

- Ask questions about academic PDFs.
- Retrieve information from resumes.
- Search across multiple documents.
- Understand technical documentation.
- Find specific information with page citations.

## 🎯 Project Objective

To develop an intelligent document question-answering application that combines semantic retrieval, keyword search, and large language models to provide relevant answers grounded in uploaded PDF documents.