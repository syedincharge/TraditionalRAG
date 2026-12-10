"""FAISS vector store: persist chunk embeddings and search them."""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from src.embedding import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL,
    EmbeddingManager,
    split_documents,
)

logger = logging.getLogger(__name__)

INDEX_FILENAME = "faiss.index"
METADATA_FILENAME = "metadata.json"


class FaissVectorStore:
    """An inner-product FAISS index plus the metadata for each vector.

    Vectors are stored L2-normalized and the index is ``IndexFlatIP``, so the
    score FAISS returns is the cosine similarity in ``[-1, 1]`` - higher is
    better. Mixing normalized vectors with an L2 index would invert the
    ranking's meaning, so normalization is enforced on both sides.
    """

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        embedding_model: str = DEFAULT_MODEL,
    ) -> None:
        self.persist_dir = persist_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model

        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []
        self._manager: Optional[EmbeddingManager] = None

        os.makedirs(self.persist_dir, exist_ok=True)

    @property
    def manager(self) -> EmbeddingManager:
        """The embedding model, loaded on first use."""
        if self._manager is None:
            self._manager = EmbeddingManager(self.embedding_model)
        return self._manager

    def __len__(self) -> int:
        return 0 if self.index is None else int(self.index.ntotal)

    # ---------------------------------------------------------------- build

    def build_from_documents(self, documents: List[Any]) -> "FaissVectorStore":
        """Chunk, embed and index raw documents, then persist to disk."""
        logger.info("Building vector store from %d raw document(s)", len(documents))

        chunks = split_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            raise ValueError("Chunking produced nothing; cannot build an index")

        embeddings = self.manager.embed_documents(chunks, show_progress_bar=True)
        self.add_documents(chunks, embeddings)
        self.save()
        return self

    def add_documents(self, chunks: List[Any], embeddings: np.ndarray) -> None:
        """Index embeddings together with each chunk's text and provenance."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Got {len(chunks)} chunks but {len(embeddings)} embeddings"
            )

        metadatas = []
        for chunk in chunks:
            source = (getattr(chunk, "metadata", None) or {})
            metadatas.append(
                {
                    "text": getattr(chunk, "page_content", "") or "",
                    "source": source.get("source"),
                    "page": source.get("page"),
                    "start_index": source.get("start_index"),
                }
            )
        self.add_embeddings(embeddings, metadatas)

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Add raw vectors to the index.

        Raises:
            ValueError: If the array is not 2-D, is empty, or its dimension
                does not match an index that already exists.
        """
        vectors = np.ascontiguousarray(np.asarray(embeddings), dtype="float32")
        if vectors.ndim != 2:
            raise ValueError(f"Expected a 2-D array, got shape {vectors.shape}")
        if vectors.shape[0] == 0:
            logger.warning("No embeddings to add")
            return

        # FAISS treats inner product as cosine only for unit-length vectors.
        faiss.normalize_L2(vectors)

        dim = vectors.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        elif self.index.d != dim:
            raise ValueError(
                f"Index has dimension {self.index.d} but got vectors of {dim}. "
                "A different embedding model cannot be mixed into one index."
            )

        self.index.add(vectors)
        self.metadata.extend(metadatas or [{} for _ in range(len(vectors))])
        logger.info(
            "Added %d vector(s); index now holds %d", len(vectors), len(self)
        )

    # ------------------------------------------------------------ persistence

    @property
    def index_path(self) -> str:
        return os.path.join(self.persist_dir, INDEX_FILENAME)

    @property
    def metadata_path(self) -> str:
        return os.path.join(self.persist_dir, METADATA_FILENAME)

    def save(self) -> None:
        """Write the index and its metadata to ``persist_dir``.

        Raises:
            RuntimeError: If there is no index to save.
        """
        if self.index is None:
            raise RuntimeError("Nothing to save - add embeddings first")

        os.makedirs(self.persist_dir, exist_ok=True)
        faiss.write_index(self.index, self.index_path)

        # JSON rather than pickle: inspectable, and loading it cannot execute
        # code from a file someone else wrote.
        payload = {
            "embedding_model": self.embedding_model,
            "dimension": int(self.index.d),
            "count": len(self),
            "metadata": self.metadata,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

        logger.info("Saved %d vector(s) to %s", len(self), self.persist_dir)

    def load(self) -> "FaissVectorStore":
        """Read a previously saved index back in.

        Raises:
            FileNotFoundError: If the index or metadata file is missing.
        """
        for path in (self.index_path, self.metadata_path):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"No saved vector store at {path}. Build one first."
                )

        self.index = faiss.read_index(self.index_path)
        with open(self.metadata_path, encoding="utf-8") as handle:
            payload = json.load(handle)

        self.metadata = payload.get("metadata", [])
        saved_model = payload.get("embedding_model")
        if saved_model and saved_model != self.embedding_model:
            logger.warning(
                "Index was built with %r but this store uses %r; queries will "
                "be meaningless. Rebuild the index.",
                saved_model,
                self.embedding_model,
            )
            self.embedding_model = saved_model
            self._manager = None

        logger.info("Loaded %d vector(s) from %s", len(self), self.persist_dir)
        return self

    def exists(self) -> bool:
        """Whether a saved index is present on disk."""
        return os.path.exists(self.index_path) and os.path.exists(self.metadata_path)

    # ----------------------------------------------------------------- search

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Find the nearest vectors to a single query embedding.

        Returns:
            Up to ``top_k`` hits, each with ``rank``, ``index``, ``score``
            (cosine similarity) and ``metadata``, best first.

        Raises:
            RuntimeError: If the index is empty.
            ValueError: If ``top_k`` is not positive.
        """
        if self.index is None or len(self) == 0:
            raise RuntimeError("Index is empty - build or load the store first")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        vectors = np.ascontiguousarray(np.asarray(query_embedding), dtype="float32")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != self.index.d:
            raise ValueError(
                f"Query has dimension {vectors.shape[1]} but index expects "
                f"{self.index.d}"
            )
        faiss.normalize_L2(vectors)

        # Asking for more neighbours than exist is allowed; FAISS pads with -1.
        scores, indices = self.index.search(vectors, min(top_k, len(self)))

        results = []
        for rank, (position, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if position < 0:  # padding for a short result set
                continue
            metadata = (
                self.metadata[position] if position < len(self.metadata) else {}
            )
            results.append(
                {
                    "rank": rank,
                    "index": int(position),
                    "score": float(score),
                    "metadata": metadata,
                }
            )
        return results

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Embed a question and return the closest chunks.

        Args:
            query_text: The question.
            top_k: How many hits to retrieve.
            score_threshold: Drop hits scoring below this cosine similarity.
        """
        if not query_text or not query_text.strip():
            raise ValueError("query_text is empty")

        logger.info("Querying vector store for: %r", query_text)
        # Same model and normalization as the indexed side, or scores are junk.
        query_embedding = self.manager.embed_texts([query_text])
        hits = self.search(query_embedding, top_k=top_k)

        kept = [hit for hit in hits if hit["score"] >= score_threshold]
        logger.info("Retrieved %d hit(s) after filtering", len(kept))
        return kept
