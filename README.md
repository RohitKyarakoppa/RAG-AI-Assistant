# 🤖 RAG AI Assistant

A Retrieval-Augmented Generation (RAG) based AI assistant that allows users to upload a PDF document and ask questions about its content.

The application retrieves the most relevant information from the uploaded document and uses Google Gemini to generate a context-aware answer.

---

## 🚀 Features

- 📄 Upload PDF documents
- 🔍 Extract text from PDF files
- ✂️ Split documents into smaller chunks
- 🧠 Generate semantic embeddings using Sentence Transformers
- 🗄️ Store embeddings in ChromaDB
- 🔎 Retrieve the most relevant document chunks
- 🤖 Generate answers using Google Gemini
- 💬 Interactive chat interface using Streamlit
- 🔐 API key stored securely using environment variables
- 📚 Answers are generated using the retrieved document context

---

## 🏗️ Project Architecture

```text
                    User
                     │
                     ▼
              Upload PDF
                     │
                     ▼
              PDF Extraction
                  PyPDF
                     │
                     ▼
              Text Chunking
        RecursiveCharacterTextSplitter
                     │
                     ▼
              Text Embeddings
          Sentence Transformers
          all-MiniLM-L6-v2
                     │
                     ▼
                 ChromaDB
              Vector Database
                     │
                     │
              User Question
                     │
                     ▼
             Question Embedding
                     │
                     ▼
              Similarity Search
                     │
                     ▼
             Top Relevant Chunks
                     │
                     ▼
            Context + Question
                     │
                     ▼
                Gemini API
                     │
                     ▼
                Final Answer