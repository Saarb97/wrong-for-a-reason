import os
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Dict
import pandas as pd
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv

'''
Embedding benchmark (MTEB) leaderboard shows superior performane of many other
models comapred to OpenAI emedding models - also when focusing on clustering performance.
At the time of writing (10.07.25) Qwen3-Embedding-8B is mostly ahead of the competition on most tasks.
On clustering it achieved a score of 57.65 compared to 46.09 for text-embedding-3-small of OpenAI.
Check
https://huggingface.co/spaces/mteb/leaderboard

Can also think about clustering test on the used datasets, with the basics from here:
https://cookbook.openai.com/examples/zero-shot_classification_with_embeddings
'''

# Load environment variables from a .env file (still supported as a fallback)
load_dotenv()

# ---- Defaults / globals that are safe to keep as constants ----
# ----       By Default using OpenAI Embedding Model         ----
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_ENCODING = "cl100k_base"
MAX_TOKENS = 8000
encoding = tiktoken.get_encoding(EMBEDDING_ENCODING)

# ---- Helpers ----

class RateLimiter:
    def __init__(self, tpm_limit: int, rpm_limit: int | None = None, utilization: float = 0.85):
        self.tpm = tpm_limit * utilization
        self.rpm = (rpm_limit * utilization) if rpm_limit else None
        self.tokens = self.tpm     # token bucket capacity
        self.reqs = self.rpm if self.rpm else float('inf')
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def _refill(self):
        now = time.monotonic()
        elapsed = now - self.last
        self.last = now
        self.tokens = min(self.tpm, self.tokens + (self.tpm/60.0)*elapsed)
        if self.rpm is not None:
            self.reqs = min(self.rpm, self.reqs + (self.rpm/60.0)*elapsed)

    def acquire(self, tokens_need: int, requests_need: int = 1):
        while True:
            with self.lock:
                self._refill()
                enough_tokens = self.tokens >= tokens_need
                enough_reqs = (self.reqs >= requests_need)
                if enough_tokens and enough_reqs:
                    self.tokens -= tokens_need
                    if self.rpm is not None:
                        self.reqs -= requests_need
                    return
                # compute time to wait for whichever is limiting
                wait_t = 0.0
                if not enough_tokens:
                    wait_t = max(wait_t, (tokens_need - self.tokens) / (self.tpm/60.0))
                if self.rpm is not None and not enough_reqs:
                    wait_t = max(wait_t, (requests_need - self.reqs) / (self.rpm/60.0))
            time.sleep(max(0.01, wait_t))


def _backoff_sleep(attempt: int, base: float = 1.0, cap: float = 60.0):
    # exponential backoff with jitter
    delay = min(cap, base * (2 ** attempt)) * (0.5 + random.random() * 0.5)
    time.sleep(delay)


def get_embedding_strict(
    text: str,
    *,
    client: OpenAI,
    model: str = DEFAULT_EMBEDDING_MODEL,
    max_retries: int = 6
) -> List[float]:
    """
    Never returns None. Raises on failure after retries.
    Retries broadly (rate limits, timeouts, 5xx, connection errors).
    """
    if not isinstance(text, str):
        raise ValueError("Text is not a string")
    # normalize & truncate
    text = text.replace("\n", " ")
    tokens = encoding.encode(text)
    if len(tokens) > MAX_TOKENS:
        text = encoding.decode(tokens[:MAX_TOKENS])

    attempt = 0
    while True:
        try:
            r = client.embeddings.create(model=model, input=text)
            emb = r.data[0].embedding
            if not isinstance(emb, list) or not emb:
                raise RuntimeError("Embedding payload malformed")
            return emb
        except Exception as e:
            if attempt >= max_retries:
                raise RuntimeError(f"Embedding failed after {max_retries} retries: {e}") from e
            _backoff_sleep(attempt)
            attempt += 1


def process_single_row_for_embedding(
    list_pos: int,
    text_val,
    *,
    limiter: RateLimiter,
    client: OpenAI,
    embedding_model: str
):
    s = str(text_val).replace("\n", " ")
    toks = encoding.encode(s)
    if len(toks) > MAX_TOKENS:
        s = encoding.decode(toks[:MAX_TOKENS])
        toks = toks[:MAX_TOKENS]

    # Block until we have budget
    limiter.acquire(tokens_need=len(toks), requests_need=1)

    emb = get_embedding_strict(s, client=client, model=embedding_model)  # strict retrier
    return list_pos, emb


def process_dataframe_with_embeddings_v2(
    df: pd.DataFrame,
    text_column_name: str,
    output_filename: str,
    *,
    api_key: Optional[str] = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    max_workers: int = 50,
    max_requests_per_minute: int = 3000,
    tpm_limit: int = 1_000_000,
    rpm_limit: Optional[int] = 3000,
    utilization: float = 0.85,
    time_window: int = 62,  # unused now but kept for signature compatibility
    delay_per_request: Optional[float] = None,
) -> pd.DataFrame:
    """
    Strict mode: fails fast on any row that can't be embedded instead of writing None.

    Parameters added/changed:
      - api_key: Optional[str]  -> If not provided, falls back to OPENAI_API_KEY/.env.
      - embedding_model: str    -> Choose the embedding model per-call.
      - tpm_limit/rpm_limit/utilization -> Configure the RateLimiter per-call.
    """
    if text_column_name not in df.columns:
        raise KeyError(f"Text column '{text_column_name}' not found")

    # Resolve API key (param > env)
    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise RuntimeError("No API key provided. Pass api_key=... or set OPENAI_API_KEY in environment/.env")

    # Create a client scoped to this call
    client = OpenAI(api_key=resolved_key)

    # Build a per-call rate limiter
    limiter = RateLimiter(tpm_limit=tpm_limit, rpm_limit=rpm_limit, utilization=utilization)

    # Stable positional list of texts
    texts = df[text_column_name].tolist()

    # Compute a safe per-request delay if not provided
    if delay_per_request is None:
        # Per-worker delay that keeps total <= max_requests_per_minute (approximate but effective with threads)
        delay_per_request = max(0.0, 60.0 * max_workers / float(max_requests_per_minute))

    print(f"Embedding {len(texts)} rows with {max_workers} workers; per-request delay ≈ {delay_per_request:.3f}s")

    results: Dict[int, List[float]] = {}
    # Submit tasks
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_single_row_for_embedding,
                i,
                texts[i],
                limiter=limiter,
                client=client,
                embedding_model=embedding_model,
            ): i
            for i in range(len(texts))
        }

        processed = 0
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                pos, emb = fut.result()
                results[pos] = emb
            except Exception as e:
                # Fail fast with context; do not write a parquet with None
                raise RuntimeError(f"Embedding failed at row {i}: {e}") from e

            processed += 1
            if processed % 100 == 0 or processed == len(texts):
                print(f"Processed {processed}/{len(texts)}")

    # Sanity checks
    if len(results) != len(texts):
        missing = sorted(set(range(len(texts))) - results.keys())[:10]
        raise RuntimeError(f"Missing embeddings for positions: {missing}")

    embeddings: List[List[float]] = [results[i] for i in range(len(texts))]

    # All good - write parquet
    out_df = pd.DataFrame({"embedding": embeddings})

    out_dir = os.path.dirname(output_filename)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    out_df.to_parquet(output_filename, index=False)
    print(f"Wrote {len(out_df)} embeddings to {output_filename}")
    return out_df
