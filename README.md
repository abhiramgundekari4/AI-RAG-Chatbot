# PDF Q&A (RAG Chatbot)

A Streamlit app for asking questions over uploaded PDF documents using Retrieval-Augmented Generation (RAG).

Live app: https://ai-rag-chatbot-abhiram.streamlit.app/

## How it works

1. Extracts text from the uploaded PDF with `PyPDFLoader` and splits it into overlapping 500-character chunks.
2. Embeds the chunks locally using `sentence-transformers/all-MiniLM-L6-v2` and stores them in an in-memory FAISS index.
3. Retrieves the top 3 matching chunks for each question and sends them to Groq (`openai/gpt-oss-120b` by default) to generate a grounded answer.
4. Displays the source chunks and page numbers under each response.

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env
# add your GROQ_API_KEY to .env
streamlit run app.py
```

Optional environment variables:

- `GROQ_API_KEY`: required for generating answers via Groq.
- `GROQ_MODEL`: optional override for the chat model (defaults to `openai/gpt-oss-120b`).

## CLI scripts

The repo also includes standalone scripts for indexing PDFs placed in `data/` and testing retrieval from the terminal:

```bash
python ingest.py
python rag_chain.py
```

## Notes

- Only text-based PDFs are supported; scanned image-only PDFs won't have extractable text.
- On Streamlit Community Cloud, set `GROQ_API_KEY` under app settings -> Secrets.
