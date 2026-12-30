# PDF Question-Answering RAG Application
Upload one or more PDFs and ask questions. Answers come with file and page references.

**Live Demo:**  https://aneesdocumind-rag-pdf-chatbot.streamlit.app/

## Architecture
PDF -> pypdf (text per page) -> chunks (800 chars, 150 overlap) -> MiniLM embeddings -> FAISS
Question -> embedding -> top 4 chunks from FAISS -> Groq LLM (context-only prompt) -> answer + sources

- **Extraction:** pypdf reads each page and keeps the file name and page number.
- **Chunking:** overlap keeps meaning across chunk boundaries.
- **Embeddings:** `all-MiniLM-L6-v2` turns text into 384-number vectors locally, at no API cost.
- **Vector store:** FAISS finds the chunks closest in meaning to the question, held in RAM.
- **LLM:** default `openai/gpt-oss-120b` on Groq. Groq retired its Llama 3.x versatile/instant models for free and developer accounts on 16 August 2026. Set `GROQ_MODEL` to change it.

## Tech stack
Python 3.12, Streamlit, LangChain, pypdf, FAISS, Sentence-Transformers, Groq.

## Run on Windows (PowerShell)
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    streamlit run app.py

Open http://localhost:8501. Get a free key at https://console.groq.com/keys and paste it in the sidebar, or create `.streamlit/secrets.toml`:

    GROQ_API_KEY = "your-key-here"

## Deploy on Streamlit Community Cloud
1. Push this folder to GitHub (repo `pdf-chatbot-rag`).
2. On share.streamlit.io create an app with main file `app.py`, and choose Python 3.12 in Advanced settings.
3. Add `GROQ_API_KEY` under Secrets. Visitors will then use your key and quota. Leave it out to make each visitor enter their own.

## Example questions
- What is this document about?
- What are the fee deadlines?

## Limitations
- Scanned PDFs need OCR, which is not included.
- The prompt reduces hallucinations but cannot guarantee none. Check the cited pages.
- Retrieved text is sent to Groq, so do not upload confidential files.
- Each question is answered on its own; follow-ups should be complete questions.

## Author
Muhammad Anees, AI & Data Science student

GitHub: https://github.com/aneessheikh1590-glitch

Email: aneessheikh1590@gmail.com

## Google Colab
Open `colab_run.ipynb` in Colab and run the cells in order. It asks for this zip and your Groq key.
