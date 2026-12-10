"""Entry point for the traditional RAG pipeline.

Runnable either way:
    python -m src.app        (from the project root)
    python src/app.py        (from anywhere)

Useful flags:
    python -m src.app --preview 5        show the first 5 chunks/vectors
    python -m src.app --preview all      show everything
    python -m src.app --chars 1200       longer excerpts
    python -m src.app --full             whole chunk text, no truncation
    python -m src.app --quiet            counts only
    python -m src.app --no-embed         load and chunk only
    python -m src.app --show-docs        also print pre-chunk documents
    python -m src.app --chunk-size 500 --chunk-overlap 50

Build the index, then query the saved one without rebuilding:
    python -m src.app --quiet
    python -m src.app --load                          prompt for a question
    python -m src.app --load --query "What is attention mechanism?" --top-k 3
    python -m src.app --load --query "..." --raw      (raw list of dicts)
    python -m src.app --load --threshold 0.3          drop weak matches
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, List

import numpy as np

# When run as a plain script, Python puts src/ on sys.path instead of the
# project root, so "import src.*" would fail. Put the project root first.
# Every "src.*" import must come after this, hence the noqa: E402 markers.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_all_documents  # noqa: E402
from src.embedding import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL,
    EmbeddingManager,
    split_documents,
)
from src.search import RAGSearch  # noqa: E402
from src.vectorstore import FaissVectorStore  # noqa: E402

logger = logging.getLogger(__name__)

DATA_DIR = "notebook/data"
DEFAULT_PERSIST_DIR = "faiss_store"
EXAMPLE_QUERY = "What is attention mechanism?"
DEFAULT_PREVIEW = 3
DEFAULT_CHARS = 500
RULE = "-" * 72


def describe_source(document: Any) -> str:
    """Build a readable 'file (page N)' label from document metadata."""
    metadata = getattr(document, "metadata", None) or {}
    source = metadata.get("source") or metadata.get("file_path") or "<unknown>"
    label = Path(str(source)).name

    # PyPDFLoader pages are 0-based; CSVLoader uses "row".
    page = metadata.get("page")
    if page is not None:
        return f"{label} (page {int(page) + 1})"
    row = metadata.get("row")
    if row is not None:
        return f"{label} (row {row})"
    return label


def truncate(text: str, chars: int | None) -> str:
    """Trim text to an excerpt, noting how much was left out."""
    text = (text or "").strip()
    if chars is None or len(text) <= chars:
        return text
    return f"{text[:chars].rstrip()}... [+{len(text) - chars} chars]"


def preview_documents(
    documents: List[Any],
    limit: int | None,
    chars: int | None,
) -> None:
    """Print raw document contents, before chunking."""
    shown = documents if limit is None else documents[:limit]

    for index, document in enumerate(shown, start=1):
        full = getattr(document, "page_content", "") or ""
        print(RULE)
        print(f"DOC [{index}/{len(documents)}] {describe_source(document)}  "
              f"({len(full)} chars)")
        print(RULE)
        print(truncate(full, chars) or "<empty page - probably a scanned image>")
        print()

    remaining = len(documents) - len(shown)
    if remaining > 0:
        print(f"... {remaining} more document(s). Use --preview all to see them.\n")


def preview_chunks(chunks: List[Any], limit: int | None, chars: int | None) -> None:
    """Print chunk text with its parent document and character offset."""
    shown = chunks if limit is None else chunks[:limit]

    for index, chunk in enumerate(shown, start=1):
        full = getattr(chunk, "page_content", "") or ""
        start = (getattr(chunk, "metadata", None) or {}).get("start_index")
        offset = f" @{start}" if start is not None else ""

        print(RULE)
        print(f"CHUNK [{index}/{len(chunks)}] {describe_source(chunk)}{offset}  "
              f"({len(full)} chars)")
        print(RULE)
        print(truncate(full, chars))
        print()

    remaining = len(chunks) - len(shown)
    if remaining > 0:
        print(f"... {remaining} more chunk(s). Use --preview all to see them.\n")


def preview_vectors(
    chunks: List[Any],
    vectors: np.ndarray,
    limit: int | None,
    values: int,
) -> None:
    """Print the embedding matrix shape and the leading values of each vector."""
    norms = np.linalg.norm(vectors, axis=1)

    print(RULE)
    print(f"VECTORS  shape={tuple(vectors.shape)}  dtype={vectors.dtype}")
    print(f"         L2 norms: min={norms.min():.4f} max={norms.max():.4f}  "
          f"(1.0 => normalized, dot product is cosine similarity)")
    print(RULE)

    count = len(vectors) if limit is None else min(limit, len(vectors))
    for index in range(count):
        vector = vectors[index]
        head = ", ".join(f"{value:+.4f}" for value in vector[:values])
        label = describe_source(chunks[index]) if index < len(chunks) else "?"
        print(f"[{index + 1}/{len(vectors)}] {label}")
        print(f"    [{head}, ...]  dim={len(vector)}")

    if count < len(vectors):
        print(f"... {len(vectors) - count} more vector(s). Use --preview all.")
    print()


def ask_for_query(default: str = EXAMPLE_QUERY) -> str | None:
    """Prompt for a question, offering ``default`` on a bare Enter.

    Returns:
        The question, or ``None`` if the user asked to quit or stdin closed.
    """
    print("\nEnter a question (Enter for the example, 'q' to quit)")
    try:
        entered = input(f"  [{default}] > ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None

    if entered.lower() in {"q", "quit", "exit"}:
        return None
    return entered or default


def run_search(searcher: RAGSearch, query: str, raw: bool, chars: int) -> None:
    """Retrieve for one query and print the hits."""
    try:
        hits = searcher.retrieve(query)
    except (ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return

    print(f"\nQuery: {query!r}\n")
    if raw:
        print(hits)
        print()
    else:
        print(searcher.format_hits(hits, chars=chars))


def search_loop(searcher: RAGSearch, args: argparse.Namespace) -> int:
    """Answer ``--query``, or prompt for questions until the user quits.

    A single ``--query`` runs once and exits, so the app stays scriptable.
    With no query, prompt interactively unless stdin is not a terminal.
    """
    if args.query:
        run_search(searcher, args.query, args.raw, args.chars)
        return 0

    if args.no_ask or not sys.stdin.isatty():
        logger.info("No --query given; skipping search")
        return 0

    while True:
        query = ask_for_query()
        if query is None:
            print("Bye.")
            return 0
        run_search(searcher, query, args.raw, args.chars)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load, chunk and embed the RAG corpus, printing each stage.",
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help=f"directory to load from (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--preview",
        default=str(DEFAULT_PREVIEW),
        metavar="N|all",
        help=f"how many items to print per stage (default: {DEFAULT_PREVIEW})",
    )
    parser.add_argument(
        "--chars",
        type=int,
        default=DEFAULT_CHARS,
        metavar="N",
        help=f"excerpt length per item (default: {DEFAULT_CHARS})",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="print full text instead of an excerpt",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="print counts only, no contents",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        metavar="N",
        help=f"characters per chunk (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        metavar="N",
        help=f"characters shared between chunks (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"sentence-transformers model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--values",
        type=int,
        default=8,
        metavar="N",
        help="embedding values shown per vector (default: 8)",
    )
    parser.add_argument(
        "--no-embed",
        action="store_true",
        help="load and chunk only; skip embedding",
    )
    parser.add_argument(
        "--show-docs",
        action="store_true",
        help="also print the raw pre-chunk documents",
    )
    parser.add_argument(
        "--persist-dir",
        default=DEFAULT_PERSIST_DIR,
        help=f"where to save the FAISS index (default: {DEFAULT_PERSIST_DIR})",
    )
    parser.add_argument(
        "--query",
        metavar="TEXT",
        help=f'search for TEXT and exit (example: "{EXAMPLE_QUERY}"). '
             "Omit it to be prompted interactively.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        metavar="X",
        help="drop hits below this cosine similarity (default: 0.0)",
    )
    parser.add_argument(
        "--no-ask",
        action="store_true",
        help="never prompt for a query",
    )
    parser.add_argument(
        "--load",
        action="store_true",
        help="load the saved index and query it; skip load/chunk/embed",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="print query hits as the raw list of dicts",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        metavar="N",
        help="hits to return for --query (default: 5)",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """Run load -> chunk -> embed, printing what each stage produced."""
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # HTTP chatter from the model download drowns out our own output.
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3",
                  "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # PDF text routinely contains characters the Windows console codepage
    # cannot encode; without this, printing raises UnicodeEncodeError.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.preview.lower() == "all":
        limit: int | None = None
    else:
        try:
            limit = max(0, int(args.preview))
        except ValueError:
            logger.error("--preview expects a number or 'all', got %r", args.preview)
            return 2
    excerpt = None if args.full else args.chars

    # 0. Query a previously saved index, no rebuild.
    if args.load:
        store = FaissVectorStore(
            persist_dir=args.persist_dir,
            embedding_model=args.model,
        )
        try:
            store.load()
        except (FileNotFoundError, ValueError, OSError) as exc:
            logger.error("%s", exc)
            logger.error("Run without --load once to build the index first")
            return 1

        print(f"\nVECTOR STORE  {len(store)} vector(s), dim {store.index.d}")
        print(f"              {Path(store.index_path).resolve()}")

        searcher = RAGSearch(store, top_k=args.top_k, score_threshold=args.threshold)
        return search_loop(searcher, args)

    # 1. Load
    try:
        documents = load_all_documents(args.data_dir)
    except (FileNotFoundError, NotADirectoryError) as exc:
        logger.error("%s", exc)
        return 1

    print(f"\nTotal documents loaded: {len(documents)}")
    if not documents:
        print("Add PDF/TXT/MD/CSV/DOCX/XLSX/JSON files to "
              f"{(PROJECT_ROOT / args.data_dir).resolve()}")
        return 0

    total_chars = sum(len(getattr(d, "page_content", "") or "") for d in documents)
    print(f"Total characters: {total_chars:,}\n")

    if args.show_docs and not args.quiet:
        preview_documents(documents, limit, excerpt)

    # 2. Chunk
    try:
        chunks = split_documents(
            documents,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    if not chunks:
        logger.error("Chunking produced nothing - documents may be empty or scanned")
        return 1

    sizes = [len(c.page_content) for c in chunks]
    print(f"Total chunks: {len(chunks)}  (min {min(sizes)} / "
          f"mean {sum(sizes) // len(sizes)} / max {max(sizes)} chars)\n")

    if not args.quiet:
        preview_chunks(chunks, limit, excerpt)

    if args.no_embed:
        return 0

    # 3. Embed
    try:
        manager = EmbeddingManager(args.model)
        vectors = manager.embed_documents(chunks, show_progress_bar=True)
    except (ImportError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1

    if not args.quiet:
        preview_vectors(chunks, vectors, limit, args.values)

    # 4. Store in the vector database
    store = FaissVectorStore(
        persist_dir=args.persist_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.model,
    )
    # Reuse the model already loaded above instead of loading it twice.
    store._manager = manager
    try:
        store.add_documents(chunks, vectors)
        store.save()
    except (ValueError, RuntimeError, OSError) as exc:
        logger.error("Could not save the vector store: %s", exc)
        return 1

    print(RULE)
    print(f"VECTOR STORE  {len(store)} vector(s), dim {store.index.d}")
    print(f"              {Path(store.index_path).resolve()}")
    print(f"              {Path(store.metadata_path).resolve()}")
    print(RULE)

    # 5. Search
    searcher = RAGSearch(store, top_k=args.top_k, score_threshold=args.threshold)
    return search_loop(searcher, args)

        
if __name__ == "__main__":
    sys.exit(main())
