"""Retrieval layer: turn a question into ranked, citable chunks."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.vectorstore import FaissVectorStore

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5
DEFAULT_SCORE_THRESHOLD = 0.0


class RAGSearch:
    """Query a :class:`FaissVectorStore` and present the hits.

    Thin by design: the store owns the index and the embedding model, so this
    class only adds query handling, filtering and presentation.
    """

    def __init__(
        self,
        store: FaissVectorStore,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> None:
        self.store = store
        self.top_k = top_k
        self.score_threshold = score_threshold

    @classmethod
    def from_persisted(
        cls,
        persist_dir: str = "faiss_store",
        embedding_model: Optional[str] = None,
        **kwargs: Any,
    ) -> "RAGSearch":
        """Build a searcher from an index already saved on disk.

        Raises:
            FileNotFoundError: If no saved index is present.
        """
        store = FaissVectorStore(
            persist_dir=persist_dir,
            **({"embedding_model": embedding_model} if embedding_model else {}),
        )
        store.load()
        return cls(store, **kwargs)

    def __len__(self) -> int:
        return len(self.store)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Return the chunks most similar to ``query``, best first.

        Args:
            query: The question.
            top_k: Hits to return; falls back to the instance default.
            score_threshold: Minimum cosine similarity; falls back to the
                instance default.

        Returns:
            Hits with ``rank``, ``score``, ``text``, ``source``, ``page`` and
            a ``citation`` label ready to print.

        Raises:
            ValueError: If the query is blank.
            RuntimeError: If the store holds no vectors.
        """
        if not query or not query.strip():
            raise ValueError("Query is empty")

        hits = self.store.query(
            query.strip(),
            top_k=self.top_k if top_k is None else top_k,
            score_threshold=(
                self.score_threshold if score_threshold is None else score_threshold
            ),
        )
        return [self._flatten(hit) for hit in hits]

    @staticmethod
    def _flatten(hit: Dict[str, Any]) -> Dict[str, Any]:
        """Lift the stored metadata up to the top level and add a citation."""
        metadata = hit.get("metadata") or {}
        source = metadata.get("source")
        name = Path(str(source)).name if source else "<unknown>"
        page = metadata.get("page")
        citation = f"{name} (page {int(page) + 1})" if page is not None else name

        return {
            "rank": hit["rank"],
            "score": hit["score"],
            "text": metadata.get("text", ""),
            "source": source,
            "page": page,
            "citation": citation,
            "index": hit.get("index"),
        }

    def format_hits(self, hits: List[Dict[str, Any]], chars: int = 300) -> str:
        """Render hits as readable text, with citations."""
        if not hits:
            return (
                f"  No matches above the score threshold "
                f"({self.score_threshold:+.2f})."
            )

        lines = []
        for hit in hits:
            text = " ".join((hit["text"] or "").split())
            if len(text) > chars:
                text = f"{text[:chars].rstrip()}..."
            lines.append(
                f"  #{hit['rank']}  score={hit['score']:+.4f}  {hit['citation']}"
            )
            lines.append(f"      {text}")
            lines.append("")
        return "\n".join(lines)

    def answer_context(self, query: str, **kwargs: Any) -> str:
        """Concatenate the retrieved chunks into a prompt context block.

        This is what you would hand to an LLM alongside the question.
        """
        hits = self.retrieve(query, **kwargs)
        blocks = [f"[{hit['citation']}]\n{hit['text']}" for hit in hits]
        return "\n\n".join(blocks)
