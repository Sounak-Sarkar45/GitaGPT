# GitaGPT — Flask RAG Chatbot

A conversational interface for the Bhagavad Gita powered by FAISS + FastEmbed + Groq.

## Project structure

```
gitagpt_flask/
├── app.py                  # Flask application & RAG logic
├── requirements.txt
├── .env.example            # Copy to .env and fill in your values
├── templates/
│   └── index.html          # Chat UI
└── vectorstore/            # Created automatically on first run
```

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Then edit .env with your values (see below)

# 3. Run
python app.py
```

The app opens in your browser automatically at http://127.0.0.1:5000.

## .env variables

| Variable | Description | Default |
|---|---|---|
| `PDF_PATH` | Absolute path to your Gita PDF | *(required on first run)* |
| `GROQ_API_KEY` | Groq API key — free at https://console.groq.com | *(required)* |
| `GROQ_MODEL` | Groq model name | `llama-3.1-8b-instant` |
| `EMBEDDING_MODEL` | FastEmbed model name | `sentence-transformers/all-MiniLM-L6-v2` |
| `CHUNK_SIZE` | Characters per chunk | `1000` |
| `CHUNK_OVERLAP` | Overlap between chunks | `200` |
| `TOP_K` | Retrieved chunks per query | `6` |
| `VECTORSTORE_PATH` | Directory to save/load the FAISS index | `vectorstore` |

## First run vs. subsequent runs

- **First run** — `vectorstore/` folder does not exist → the app loads the PDF, splits it, builds a FAISS index with FastEmbed, saves it to disk, then starts the chat UI.
- **Subsequent runs** — `vectorstore/` folder already exists → the index is loaded directly and the chat UI opens immediately (no PDF processing).

To force a rebuild, simply delete the `vectorstore/` directory and restart.

## Embeddings — FastEmbed vs HuggingFace

The original script used `HuggingFaceEmbeddings` which depends on PyTorch.  
This version uses **`FastEmbedEmbeddings`** (via the `fastembed` package), which is:
- Lighter — no PyTorch dependency
- Faster — built on ONNX Runtime
- Compatible — drop-in for FAISS

The default model is `sentence-transformers/all-MiniLM-L6-v2` (same as before).
