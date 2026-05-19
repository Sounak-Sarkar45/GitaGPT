import os
import re
import sys
import webbrowser
import threading
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, Response, stream_with_context

from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

# ── Load environment ──────────────────────────────────────────────────────────
load_dotenv()

PDF_PATH        = os.getenv("PDF_PATH", "")
GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL      = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", 200))
TOP_K           = int(os.getenv("TOP_K", 6))
VECTORSTORE_PATH = os.getenv("VECTORSTORE_PATH", "vectorstore")

os.environ["FASTEMBED_CACHE_PATH"] = "./fastembed_cache"

app = Flask(__name__)

# ── Global RAG chain (loaded once) ────────────────────────────────────────────
qa_chain = None


# ── PDF helpers ───────────────────────────────────────────────────────────────
def load_pdf(path: str) -> list[Document]:
    try:
        loader = PyMuPDFLoader(path)
        docs = loader.load()
        loader_used = "PyMuPDF"
    except Exception as e:
        print(f"PyMuPDF failed ({e}), falling back to PyPDF...")
        loader = PyPDFLoader(path)
        docs = loader.load()
        loader_used = "PyPDF"

    total_chars = sum(len(d.page_content) for d in docs)
    print(f"✅ Loaded {len(docs)} pages using {loader_used}")
    print(f"   Total characters extracted: {total_chars:,}")
    return docs


def clean_docs(docs: list[Document]) -> list[Document]:
    cleaned = []
    for doc in docs:
        text = doc.page_content
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)
        text = text.strip()
        if len(text) > 50:
            doc.page_content = text
            cleaned.append(doc)
    print(f"✅ Kept {len(cleaned)}/{len(docs)} non-empty pages after cleaning")
    return cleaned


# ── Vectorstore build / load ──────────────────────────────────────────────────
def build_vectorstore() -> FAISS:
    print("📄 Loading PDF...")
    pages = load_pdf(PDF_PATH)
    pages_cleaned = clean_docs(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages_cleaned)
    print(f"✅ {len(chunks)} chunks created")

    print(f"⚙️  Loading FastEmbed model: {EMBEDDING_MODEL}")
    embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)

    print("🔨 Building FAISS index...")
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(VECTORSTORE_PATH)
    print(f"✅ FAISS index saved to '{VECTORSTORE_PATH}' — {vs.index.ntotal} vectors")
    return vs


def load_vectorstore() -> FAISS:
    print(f"📂 Loading existing FAISS index from '{VECTORSTORE_PATH}'...")
    embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
    vs = FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)
    print(f"✅ FAISS index loaded — {vs.index.ntotal} vectors")
    return vs


def init_rag_chain(vectorstore: FAISS):
    global qa_chain

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )

    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL,
        temperature=0.3,
        max_tokens=768,
    )

    prompt_template = """You are an expert on the Bhagavad Gita.
Use the following excerpts from the Bhagavad Gita to answer the question.
Be specific and cite the chapter/verse if mentioned in the context.
If the context does not contain relevant information, say "The provided excerpts don't cover this topic."

Context:
{context}

Question: {question}

Answer:"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"],
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT},
    )
    print("✅ RAG chain ready!")


# ── Flask routes ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    global qa_chain
    if qa_chain is None:
        return jsonify({"error": "RAG chain not initialised yet."}), 503

    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "No question provided."}), 400

    try:
        result = qa_chain.invoke({"query": question})
        answer = result["result"]

        sources = []
        seen = set()
        for doc in result.get("source_documents", []):
            page = doc.metadata.get("page", "?")
            snippet = doc.page_content[:200].strip()
            key = (page, snippet[:60])
            if key not in seen:
                seen.add(key)
                sources.append({"page": page, "snippet": snippet})

        return jsonify({"answer": answer, "sources": sources})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "chain_ready": qa_chain is not None})


# ── Startup ───────────────────────────────────────────────────────────────────
def startup():
    vs_exists = Path(VECTORSTORE_PATH).exists() and any(Path(VECTORSTORE_PATH).iterdir())

    if vs_exists:
        vs = load_vectorstore()
    else:
        if not PDF_PATH or not Path(PDF_PATH).exists():
            print(f"❌ PDF not found at: '{PDF_PATH}'\n   Set PDF_PATH in your .env file.")
            sys.exit(1)
        vs = build_vectorstore()

    init_rag_chain(vs)


def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")


if __name__ == "__main__":
    startup()
    # Open browser after a short delay to let Flask start
    threading.Timer(1.2, open_browser).start()
    app.run(debug=False, port=5000)
