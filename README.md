# Website AI Assistant (Demo)

An AI chatbot trained on a client's website. It uses **Gemini** for embeddings and answers, and **Pinecone** as the vector database.

## Setup (once)
1. Fill in `.env`: `GEMINI_API_KEY`, `PINECONE_API_KEY`, `SITE_URL`, `BUSINESS_NAME`, `ASSISTANT_NAME`.
2. Install dependencies (already done if `.venv` exists):
   ```
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```

## Run
```
.\.venv\Scripts\python ingest.py      # scrape site -> Pinecone (re-run anytime to refresh)
.\.venv\Scripts\python app.py         # open http://localhost:8000
```

- Scraped pages are saved to `data/pages.json` so you can check what was captured.
- `python ingest.py https://other-site.com --max-pages 50` lets you point it at any site.
- Re-running `ingest.py` wipes and rebuilds the namespace (use `--keep` to append).
