"""Load every supported file in a data directory into LangChain documents."""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    JSONLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
)

logger = logging.getLogger(__name__)

# Project root: .../TraditionalRAG (this file lives in src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directory names skipped during the walk: caches and persisted indexes
# hold no source documents.
SKIP_DIRS = {
    ".git",
    ".ipynb_checkpoints",
    ".ruff_cache",
    "__pycache__",
    "vector_store",
}

# Extension -> factory producing a configured loader for a single file.
LOADERS: Dict[str, Callable[[Path], Any]] = {
    ".pdf": lambda p: PyPDFLoader(str(p)),
    ".txt": lambda p: TextLoader(str(p), encoding="utf-8", autodetect_encoding=True),
    ".md": lambda p: TextLoader(str(p), encoding="utf-8", autodetect_encoding=True),
    ".csv": lambda p: CSVLoader(str(p), encoding="utf-8"),
    ".docx": lambda p: Docx2txtLoader(str(p)),
    ".xlsx": lambda p: UnstructuredExcelLoader(str(p), mode="elements"),
    ".xls": lambda p: UnstructuredExcelLoader(str(p), mode="elements"),
    ".json": lambda p: JSONLoader(str(p), jq_schema=".", text_content=False),
}


def load_all_documents(data_dir: str) -> List[Any]:
    """Load all supported files from a directory into LangChain documents.

    Supported: PDF, TXT, MD, CSV, Word (.docx), Excel (.xlsx/.xls), JSON.
    Files are walked recursively; cache and index directories (see
    ``SKIP_DIRS``) are ignored. A file that fails to load (corrupt, or a
    missing optional dependency) is logged and skipped rather than aborting
    the whole run.

    Args:
        data_dir: Directory to scan. A relative path is resolved against the
            project root, so the result does not depend on the current
            working directory.

    Returns:
        A flat list of LangChain ``Document`` objects.

    Raises:
        FileNotFoundError: If the directory does not exist.
        NotADirectoryError: If the path exists but is not a directory.
    """
    data_path = Path(data_dir)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    data_path = data_path.resolve()

    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")
    if not data_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {data_path}")

    logger.info("Scanning %s", data_path)

    # Single walk, case-insensitive suffix match, deterministic order.
    files = sorted(
        path
        for path in data_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in LOADERS
        and not SKIP_DIRS.intersection(path.relative_to(data_path).parts[:-1])
    )
    if not files:
        logger.warning("No supported files found in %s", data_path)
        return []

    documents: List[Any] = []
    for path in files:
        try:
            loaded = LOADERS[path.suffix.lower()](path).load()
        except ImportError as exc:
            logger.error("Skipping %s - missing dependency: %s", path.name, exc)
            continue
        except Exception as exc:
            logger.error("Skipping %s - failed to load: %s", path.name, exc)
            continue

        logger.info("Loaded %d document(s) from %s", len(loaded), path.name)
        documents.extend(loaded)

    logger.info("Loaded %d document(s) from %d file(s)", len(documents), len(files))
    return documents
