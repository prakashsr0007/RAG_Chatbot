# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **Python, Pandas, Sentence Transformers, FAISS / ChromaDB, Open-Weight LLMs (Groq, Ollama, Hugging Face), and Streamlit**. The chatbot answers user questions **strictly from the supplied dataset** and refuses out-of-dataset questions without hallucinating.

***This is the deployed link for my website - https://prakashsr0007-rag-chatbot-app-jumyjw.streamlit.app/***

## Architecture

```
User Question
   │
   ▼
Sentence Transformers (all-MiniLM-L6-v2, L2-normalized 384-d vectors)
   │
   ▼
Vector Database (FAISS IndexFlatIP or ChromaDB Cosine Index)
   │
   ▼
Top-K Relevant Records + Cosine Similarity Scores
   │
   ├──► Below Similarity Threshold ──► "I could not find this information in the provided dataset."
   │
   ▼
Grounded LLM Prompt (System Guardrail + Retrieved Context + User Question)
   │
   ▼
Open-Weight LLM (Groq / Ollama / Hugging Face)
   │
   ▼
Grounded Answer with [Source N] Citations ──► Streamlit Chat UI
```

## Key Features

- **Data Cleaning & Chunking (`src/data_loader.py`)**: Reads `.csv` or `.json` datasets via Pandas, normalizes blank/sentinel values, removes empty/missing rows and duplicate entries, reports cleaning statistics, and formats each record into searchable chunks with metadata.
- **Dense Semantic Embeddings (`src/embeddings.py`)**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) with L2 normalization for cosine similarity search.
- **Dual Vector Store Support (`src/vector_store.py`)**: Switch between **FAISS** (`IndexFlatIP`) and **ChromaDB** (`hnsw:space="cosine"`) directly from the UI sidebar.
- **Strict Grounding / Anti-Hallucination (`src/rag_pipeline.py`)**:
  - Enforces the exact grounding rule: *"Answer using only the retrieved context. If the context does not contain the answer, say: 'I could not find this information in the provided dataset.' Do not invent facts."*
  - Combines a minimum cosine similarity threshold check with strict prompt-level refusal and inline `[Source N]` citations.
- **Multi-Provider Open-Weight LLM Support**:
  - **Groq** (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`)
  - **Ollama** (`llama3.2`, `llama3.1`, `qwen2.5:7b`, `mistral`)
  - **Hugging Face Inference API** (`meta-llama/Llama-3.2-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`)
  - **Hugging Face Local (`transformers`)** (`Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`) — runs offline/without an API key.
- **Streamlit UI (`app.py`)**:
  - **Chat Assistant**: Conversation history, sample quick-ask buttons, similarity badges, expandable retrieved source rows with cosine similarity bars, and inspectable LLM prompts.
  - **Dataset Explorer**: Raw vs. cleaned row metrics, category breakdown chart, and searchable table. Supports uploading custom `.csv` / `.json` datasets.
  - **Evaluation & Grounding**: Live 12-question benchmark comparing retrieval accuracy, out-of-dataset refusal rate, and groundedness.

## Project Structure

```
chatbot/
├── app.py                     # Streamlit web application
├── run_evaluation.py          # CLI benchmark runner that generates TEST_REPORT.md
├── requirements.txt           # Python dependencies
├── .env.example               # Template for optional API keys
├── README.md                  # Setup and usage documentation
├── TEST_REPORT.md             # Evaluation report on 12 factual/paraphrased/out-of-dataset queries
├── data/
│   ├── university_faq.csv     # Primary dataset (511 raw rows -> 505 clean FAQs across University, Personal Dev, Fashion, Cybersecurity & Education)
│   └── sample_courses.json    # Sample JSON dataset (15 university courses)
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # CSV/JSON ingestion, missing/duplicate cleaning, chunking
│   ├── embeddings.py          # SentenceTransformer wrapper
│   ├── vector_store.py        # FAISS and ChromaDB backends
│   ├── rag_pipeline.py        # Retrieval, threshold guard, LLM calls, grounding prompt
│   └── evaluator.py           # 12-question evaluation suite
├── tests/
│   └── test_rag.py            # Automated pytest unit & integration tests
└── screenshots/               # UI screenshots of the working chatbot
```

## Setup & Installation

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure an LLM provider (optional for local Hugging Face):**
   Copy `.env.example` to `.env` and add your key if using **Groq** or **Hugging Face Inference API**:
   ```env
   GROQ_API_KEY=gsk_your_key_here
   HF_TOKEN=hf_your_token_here
   OLLAMA_HOST=http://localhost:11434
   ```
   - **No API key?** Select **Hugging Face (Local)** in the sidebar (default when `GROQ_API_KEY` is not set) to run `Qwen/Qwen2.5-0.5B-Instruct` locally via PyTorch + Transformers.
   - **Using Ollama?** Install Ollama, run `ollama pull llama3.2`, and select **Ollama** in the sidebar.

## Running the Chatbot

```bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Running Tests & Evaluation

- **Run unit & retrieval tests:**
  ```bash
  python -m pytest -v
  ```

- **Run the 12-question RAG evaluation report:**
  ```bash
  python run_evaluation.py --backend FAISS
  ```
  Or with Groq:
  ```bash
  python run_evaluation.py --provider Groq --model llama-3.3-70b-versatile --backend FAISS
  ```
  This updates `TEST_REPORT.md` and `evaluation_results.json`.

## Screenshots

Screenshots of the working chatbot are stored in `screenshots/`:
- `screenshots/01_chat_grounded_answer.png` — Grounded factual response with expanded retrieved source rows and cosine similarity scores.
- `screenshots/02_out_of_dataset_refusal.png` — Conversation history showing both a grounded answer and strict out-of-dataset refusal (`"I could not find this information in the provided dataset."`).
- `screenshots/03_dataset_explorer.png` — Dataset cleaning summary (106 raw rows -> 100 clean records, 3 missing & 3 duplicates removed), category chart, and searchable table.
- `screenshots/04_evaluation_tab.png` — 15-question evaluation suite showing retrieval accuracy, out-of-dataset refusal rate, and overall grounded accuracy.
