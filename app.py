import os
import requests
import faiss
import gradio as gr
import numpy as np
import pandas as pd

from groq import Groq
from sentence_transformers import SentenceTransformer

# =========================
# API KEY (Colab + HF)
# =========================
try:
    # Google Colab
    from google.colab import userdata
    GROQ_API_KEY = userdata.get("GROQ_API_KEY")
except:
    # Hugging Face Spaces
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY not found")

# =========================
# CONFIG
# =========================
LLM_MODEL = "llama-3.3-70b-versatile"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 4

# =========================
# GOOGLE DRIVE CSV (PUBLIC)
# =========================
CSV_URL = "https://drive.google.com/uc?id=1zyjM0LkyrFDs2gJo87-GIeQPQH0VSDVZ"
CSV_PATH = "knowledge_base.csv"

# =========================
# INIT
# =========================
client = Groq(api_key=GROQ_API_KEY)
embedder = SentenceTransformer(EMBED_MODEL)

documents = []
faiss_index = None

# =========================
# LOAD CSV
# =========================
def load_csv():
    global documents, faiss_index

    if not os.path.exists(CSV_PATH):
        r = requests.get(CSV_URL)
        with open(CSV_PATH, "wb") as f:
            f.write(r.content)

    df = pd.read_csv(CSV_PATH).fillna("")

    # Convert rows → natural language
    documents = [
        " | ".join([f"{col}: {row[col]}" for col in df.columns])
        for _, row in df.iterrows()
    ]

    embeddings = embedder.encode(documents).astype("float32")

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss.normalize_L2(embeddings)
    faiss_index.add(embeddings)

    return f"✅ Knowledge base loaded ({len(documents)} rows)"

status = load_csv()

# =========================
# RAG QA
# =========================
def answer_question(question):
    if not question.strip():
        return "⚠️ Please enter a valid question."

    query_emb = embedder.encode([question]).astype("float32")
    faiss.normalize_L2(query_emb)

    scores, indices = faiss_index.search(query_emb, TOP_K)
    retrieved_docs = [documents[i] for i in indices[0]]

    context = "\n\n".join(retrieved_docs)

    prompt = f"""
You are a factual assistant.

Answer the question ONLY using the context.
If the answer is not present, say exactly:
"I don't know based on the provided data."

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content

# =========================
# UI — HCI + GEN-Z STYLE
# =========================
css = """
body {
    background: linear-gradient(135deg,#1e1b4b,#312e81);
    font-family: Inter, system-ui;
}
.gr-box {
    background:#111827;
    border-radius:14px;
    padding:16px;
}
.gr-button {
    background: linear-gradient(90deg,#ec4899,#8b5cf6);
    color:white;
    font-weight:600;
    border-radius:12px;
}
textarea {
    background:#020617 !important;
    color:white !important;
    border-radius:12px;
}
"""

with gr.Blocks(css=css) as demo:
    gr.Markdown(
        "<h1 style='color:#ec4899'>📊 CSV RAG Knowledge Assistant</h1>"
        "<p style='color:#c7d2fe'>Ask questions strictly from the knowledge base</p>"
    )

    gr.Markdown(f"<div class='gr-box'><b>Status:</b> {status}</div>")

    question = gr.Textbox(
        label="Your Question",
        placeholder="Ask something from the CSV knowledge base...",
        lines=1
    )

    answer = gr.Markdown(
        label="Answer",
        value="🧠 Answer will appear here"
    )

    gr.Button("Get Answer 🚀").click(
        answer_question,
        inputs=question,
        outputs=answer
    )

demo.launch()
