"""Chunking and embedding generation for the traditional RAG pipeline."""

import logging
from typing import Any, List, Optional

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_MODEL = "all-MiniLM-L6-v2"


def split_documents(
    documents: List[Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Any]:
    """Split documents into overlapping chunks for retrieval.

    Args:
        documents: Documents from :func:`src.data_loader.load_all_documents`.
        chunk_size: Target characters per chunk.
        chunk_overlap: Characters shared between neighbouring chunks, so a
            sentence split across a boundary still appears whole somewhere.

    Returns:
        The chunked documents, metadata preserved from their parents.

    Raises:
        ValueError: If the chunk sizes are not a usable pair.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size}), otherwise splitting cannot progress"
        )

    if not documents:
        logger.warning("No documents to split")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    # Drop chunks that are only whitespace - they embed to noise.
    chunks = [c for c in chunks if (c.page_content or "").strip()]

    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))
    return chunks


class EmbeddingManager:
    """Generates sentence embeddings with a SentenceTransformer model."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        """Load the embedding model.

        Args:
            model_name: HuggingFace sentence-transformers model name.

        Raises:
            ImportError: If sentence-transformers is not installed.
            RuntimeError: If the model cannot be loaded.
        """
        self.model_name = model_name
        self.model: Optional[Any] = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "sentence-transformers is required for embeddings: "
                "pip install sentence-transformers"
            ) from exc

        logger.info("Loading embedding model: %s", self.model_name)
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load embedding model {self.model_name!r}: {exc}"
            ) from exc

        logger.info("Model loaded. Embedding dimension: %d", self.embedding_dimension)

    @property
    def embedding_dimension(self) -> int:
        """Vector length produced by this model."""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        # Recent sentence-transformers renamed this to get_embedding_dimension
        # and warns on the old name; older versions only have the old one.
        if hasattr(self.model, "get_embedding_dimension"):
            return int(self.model.get_embedding_dimension())
        return int(self.model.get_sentence_embedding_dimension())

    def get_embedding_dimension(self) -> int:
        """Alias kept for the notebook's call style."""
        return self.embedding_dimension

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """Embed a list of strings.

        Args:
            texts: Strings to embed.
            batch_size: Texts encoded per forward pass.
            show_progress_bar: Print a progress bar while encoding.
            normalize: Return unit-length vectors, so a dot product is the
                cosine similarity.

        Returns:
            Array of shape ``(len(texts), embedding_dimension)``. An empty
            input gives an empty array of shape ``(0, embedding_dimension)``.

        Raises:
            RuntimeError: If the model is not loaded.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        if not texts:
            logger.warning("No texts to embed")
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        logger.info("Generating embeddings for %d text(s)...", len(texts))
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        logger.info("Embeddings ready: shape %s", tuple(embeddings.shape))
        return embeddings

    def embed_documents(self, chunks: List[Any], **kwargs: Any) -> np.ndarray:
        """Embed the ``page_content`` of each chunk."""
        return self.embed_texts([c.page_content for c in chunks], **kwargs)

    # Kept for parity with the notebook's naming.
    generate_embeddings = embed_texts
