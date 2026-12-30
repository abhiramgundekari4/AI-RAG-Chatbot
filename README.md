# DocDesk

A Streamlit workspace for reading, summarizing, studying, and comparing PDF, TXT, and Markdown files using Retrieval-Augmented Generation (RAG).

Live app: https://ai-rag-chatbot-abhiram.streamlit.app/

## Features

- **Chat:** Upload one or more documents and ask grounded questions with source chunks and page numbers.
- **Bullet Points:** Generate concise or detailed bullet summaries for any single file or across all uploaded files, and export them as Markdown.
- **Flashcards:** Create an interactive Q&A study deck (5, 8, or 12 cards) with deck and list views, plus CSV export for Anki/Quizlet.
- **Compare:** Upload two or more files and compare similarities, differences (side-by-side table), and unique points—optionally focused on a topic.
- **Model choice:** Switch between `openai/gpt-oss-120b` (default) and `openai/gpt-oss-20b` from the sidebar.

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env
# add your GROQ_API_KEY to .env
streamlit run app.py
```

Optional environment variables:

- `GROQ_API_KEY`: required for generating responses via Groq.
- `GROQ_MODEL`: optional default model override (defaults to `openai/gpt-oss-120b`).

## Project files

- `app.py`: Streamlit interface (Chat, Bullet Points, Flashcards, Compare).
- `doc_utils.py`: document loaders, chunking, FAISS indexing, summary/flashcard/comparison helpers.
- `ingest.py`: standalone script to index PDFs in `data/` into `faiss_index/`.
- `rag_chain.py`: standalone CLI test for querying the local `faiss_index/`.

## Notes

- Text-based PDFs, `.txt`, and `.md` files are supported. Scanned image-only PDFs don't have extractable text.
- On Streamlit Community Cloud, set `GROQ_API_KEY` under app settings -> Secrets.
