# TraditionalRAG

A classical (non-agentic) Retrieval-Augmented Generation pipeline built on
LangChain, sentence-transformers and FAISS.

Documents in, ranked and citable passages out:

```
documents  ->  chunks  ->  embeddings  ->  FAISS index  ->  ranked passages
```

Every stage is inspectable from the command line, so you can see what the
chunker produced and what the vectors look like before trusting a retrieval
result.

## Requirements

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) (or plain `pip`)

## Setup

```bash
git clone https://github.com/syedincharge/TraditionalRAG.git
cd TraditionalRAG
uv sync
```

With pip instead:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

The embedding model (`all-MiniLM-L6-v2`, ~90 MB) downloads from the Hugging
Face Hub on first run and is cached afterwards.

## Quick start

Build the index from the sample corpus in `notebook/data/`, then ask it
something:

```bash
# 1. Load -> chunk -> embed -> save the index
python -m src.app --quiet

# 2. Query the saved index (no rebuild)
python -m src.app --load --query "What is attention mechanism?" --top-k 3
```

```
VECTOR STORE  67 vector(s), dim 384

Query: 'What is attention mechanism?'

  #1  score=+0.6076  attention.pdf (page 2)
      1. Introduction Recurrent models process tokens sequentially, which
      prevents parallelization within a training example...

  #2  score=+0.5048  attention.pdf (page 15)
      8. Conclusion We presented a sequence transduction model based entirely
      on attention...
```

Leave `--query` off to be prompted, with the example question as the default:

```bash
python -m src.app --load
```

```
Enter a question (Enter for the example, 'q' to quit)
  [What is attention mechanism?] >
```

Both `python -m src.app` and `python src/app.py` work, from any directory.

## Using your own documents

Point `--data-dir` at a folder. Supported: **PDF, TXT, MD, CSV, DOCX, XLSX,
JSON**. The walk is recursive and extension matching is case-insensitive.

```bash
python -m src.app --data-dir path/to/docs --quiet
```

A file that fails to load is logged and skipped, so one corrupt PDF cannot
abort the run. `.docx`, `.xlsx` and `.json` need optional extras
(`docx2txt`, `unstructured` + `openpyxl`, `jq`); without them those files are
reported as skipped rather than crashing.

## Inspecting each stage

| Flag | What it shows |
|---|---|
| `--show-docs` | raw documents before chunking |
| `--preview N \| all` | how many items to print per stage (default 3) |
| `--chars N` / `--full` | excerpt length, or no truncation |
| `--values N` | floats printed per embedding vector (default 8) |
| `--no-embed` | stop after chunking |
| `--quiet` | counts only |

Tuning and retrieval:

| Flag | Purpose |
|---|---|
| `--chunk-size` / `--chunk-overlap` | chunking, default 1000 / 200 characters |
| `--model` | any sentence-transformers model |
| `--persist-dir` | where the index is written (default `faiss_store/`) |
| `--query TEXT` | search once and exit |
| `--top-k N` | hits to return (default 5) |
| `--threshold X` | drop hits below this cosine similarity |
| `--raw` | print hits as the raw list of dicts |
| `--load` | query the saved index, skipping load/chunk/embed |
| `--no-ask` | never prompt (for scripts and CI) |

`python -m src.app --help` lists them all.

## Project layout

```
src/
  app.py           CLI: runs load -> chunk -> embed -> store -> search
  data_loader.py   load_all_documents() - multi-format recursive loading
  embedding.py     split_documents() + EmbeddingManager
  vectorstore.py   FaissVectorStore - index, persistence, similarity search
  search.py        RAGSearch - retrieval, filtering, citations
notebook/          exploratory notebooks and the sample corpus
```

### How the pieces fit

**`data_loader.load_all_documents(data_dir)`** walks a directory and returns
LangChain `Document` objects. An extension-to-loader registry keeps adding a
format to one line. Relative paths resolve against the project root, so
results don't depend on the working directory.

**`embedding.split_documents(docs, chunk_size, chunk_overlap)`** splits with
`RecursiveCharacterTextSplitter` and records `start_index` on each chunk, so a
passage can be traced back to its offset in the source page.

**`embedding.EmbeddingManager`** wraps `SentenceTransformer` and returns
L2-normalized vectors — which is what makes a dot product equal the cosine
similarity.

**`vectorstore.FaissVectorStore`** indexes those vectors in a
`faiss.IndexFlatIP`. Because the vectors are unit-length, the inner product
*is* the cosine similarity, so scores land in `[-1, 1]` and higher is better.
The index is saved next to a JSON sidecar holding each chunk's text, source
file, page and offset — JSON rather than pickle, so loading an index cannot
execute code and you can read the metadata yourself.

```python
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

searcher = RAGSearch.from_persisted("faiss_store", top_k=3)
for hit in searcher.retrieve("What is attention mechanism?"):
    print(hit["score"], hit["citation"])
```

**`search.RAGSearch`** flattens store results into citable records
(`text`, `source`, `page`, `citation`) and formats them. `answer_context()`
joins the retrieved passages into a citation-tagged block, ready to hand to an
LLM once you add a generation step.

## Notes

- `faiss_store/` and `vector_store/` are generated artifacts and are
  gitignored. Rebuild them with a single run.
- Secrets belong in `.env`, which is gitignored. The notebooks read
  `GROQ_API_KEY` from the environment.
- `faiss-cpu` on Windows logs a harmless `ModuleNotFoundError:
  faiss.swigfaiss_avx2` at import and falls back to the non-AVX2 build.
- The index stores the model name it was built with; loading it under a
  different model warns, because mixing models silently produces meaningless
  scores.
