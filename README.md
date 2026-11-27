# Knowledge-Based RAG Chatbot

A student project that answers questions using a local knowledge base through Retrieval-Augmented Generation (RAG).

## Features
- Search local `.txt`, `.md` and text-based `.pdf` documents.
- Split documents into overlapping chunks.
- Create semantic embeddings with Sentence Transformers.
- Retrieve relevant chunks using FAISS similarity search.
- Generate grounded answers with the Groq API.
- Show source filenames and PDF page numbers.
- Maintain chat history during the session.

## Requirements
- Python 3.10–3.12 recommended
- Internet connection for first-time model download and Groq API calls
- A Groq API key

## Setup (Windows)
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
Open `.env` and replace the placeholder with your Groq API key.

## Run
```powershell
streamlit run app.py
```
Open the local URL printed in the terminal (usually http://localhost:8501).

## Add knowledge
Put `.txt`, `.md` or text-based `.pdf` files into `knowledge_base/`. Refresh the Streamlit page after adding or changing files.

## How RAG works
1. Load knowledge files.
2. Split content into overlapping chunks.
3. Convert chunks into vector embeddings.
4. Store embeddings in a FAISS index.
5. Embed the user's question and retrieve the most similar chunks.
6. Send the question and retrieved context to the Groq language model.
7. Display the answer and retrieved source references.

## Important notes
- The Groq API key is private. Never commit `.env` to GitHub.
- Scanned PDFs may need OCR before their text can be retrieved.
- The model name used in `app.py` may need updating if Groq changes its available models.
- This is an educational prototype; validate answers before relying on them.
