"""Shared Gemini + Pinecone helpers."""
import time

from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec

import config

gemini = genai.Client(api_key=config.GEMINI_API_KEY)
pc = Pinecone(api_key=config.PINECONE_API_KEY)


def get_index(create_if_missing=False):
    if not pc.has_index(config.PINECONE_INDEX):
        if not create_if_missing:
            raise RuntimeError(
                f"Pinecone index '{config.PINECONE_INDEX}' not found. Run `python ingest.py` first."
            )
        print(f"Creating Pinecone index '{config.PINECONE_INDEX}' (dim={config.EMBED_DIM})...")
        pc.create_index(
            name=config.PINECONE_INDEX,
            dimension=config.EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
        )
        while not pc.describe_index(config.PINECONE_INDEX).status["ready"]:
            time.sleep(2)
    return pc.Index(config.PINECONE_INDEX)


def embed(texts, task_type):
    """Embed a list of texts with Gemini, batching + retrying on rate limits."""
    vectors = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(6):
            try:
                res = gemini.models.embed_content(
                    model=config.GEMINI_EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=config.EMBED_DIM,
                    ),
                )
                vectors.extend(e.values for e in res.embeddings)
                break
            except Exception as e:  # rate limit / transient errors
                if attempt == 5:
                    raise
                wait = 2 ** attempt * 2
                print(f"  embed error ({e.__class__.__name__}: {str(e)[:120]}), retrying in {wait}s")
                time.sleep(wait)
    return vectors
