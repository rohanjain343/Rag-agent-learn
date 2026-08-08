**Project Overview**
- **Description:**: Simple local RAG (retrieval-augmented generation) demo using FAISS + sentence-transformers and an LLM backend. It builds a vector store from the `data/` folder, serves a minimal web UI, and answers queries by retrieving relevant document chunks and summarizing them with an LLM.

**Setup**
- **Python:**: 3.10+ recommended. Use a virtual environment.
- **Install deps:**: Install packages from the provided requirements file:

```bash
python -m pip install -r requirement.txt
```

- **Environment variables:**: Create a `.env` file in the project root or export the `OPENROUTER_API_KEY` (or your LLM API key) as an environment variable. Example `.env` content:

```
OPENROUTER_API_KEY=sk-...
```

Note: `src/search.py` attempts to use an OpenRouter/OpenAI-style key. If you use a different provider, update `src/search.py` accordingly.

**Build the vector store (FAISS)**
- **When to run:**: Run this when you add or change documents in the `data/` folder.
- **Command:**: This script loads documents from `data/`, chunks and embeds them, and saves the FAISS index to `faiss_store/`:

```bash
python src/vectorStore.py
```

After running the build once, the index and `metadata.pkl` will be saved under `faiss_store/` and subsequent runs will load the index automatically.

**Run the web UI / API**
- **Start server:**: The app runs a simple HTTP server. Start it with:

```bash
python app.py
```

- **Open UI:**: Visit `http://127.0.0.1:8000` in your browser to use the included `index.html` interface.

- **API endpoint:**: POST JSON to `/query` to get a response. Example `curl`:

```bash
curl -X POST http://127.0.0.1:8000/query \
	-H "Content-Type: application/json" \
	-d '{"query":"Hi"}'
```

On PowerShell use:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/query -Method POST -Body '{"query":"Hi"}' -ContentType 'application/json'
```

**Behavior and tuning**
- **Similarity scoring:**: The vector store currently uses FAISS L2 distances and converts these to a simple similarity score before returning results. `src/search.py` filters out hits below a `similarity_threshold` (default 0.2) to avoid passing irrelevant context to the LLM.
- **Top-k:**: You can adjust `top_k` when calling `search_and_summarize()` in `src/search.py` to control how many neighbors are fetched.
- **Threshold tuning:**: If queries like "Hi" return irrelevant results, increase the `similarity_threshold` (e.g., 0.25–0.35) or lower it to be more permissive.

**Example: quick programmatic test**
- **Run in REPL/script:**: You can call the search method directly for quick tests.

```python
from src.search import RAGSearch
rs = RAGSearch()
print(rs.search_and_summarize("Hi", top_k=5, similarity_threshold=0.2))
```

**Improving retrieval quality**
- **Cosine similarity:**: For more robust similarity scores, switch the index to use inner-product (dot) similarity and normalize embeddings (or use `IndexFlatIP` in FAISS). This requires re-creating the index with normalized vectors.
- **Model & chunks:**: Try a stronger embedding model or adjust chunk size/overlap in `src/vectorStore.py` / `src/embedding.py` to get better semantic chunks.
- **Prompt engineering:**: Tailor the LLM prompt in `src/search.py` to be stricter about ignoring unrelated material.

**Troubleshooting**
- **No relevant documents found:**: If the API returns `No relevant documents found.`, try rebuilding the vector store or lowering the `similarity_threshold` temporarily.
- **FAISS import or CPU build errors:**: If `faiss-cpu` installation fails on Windows, consider using `faiss` wheels appropriate for your Python version or run inside WSL/Linux where FAISS is easier to install.
- **LLM errors:**: Ensure your API key and provider configuration in `.env` / `src/search.py` are correct. Check network connectivity.

**Where to change code**
- **Search/filtering:**: See [src/search.py](src/search.py#L1-L200) for `search_and_summarize()` and the `similarity_threshold` default.
- **Vector store:**: See [src/vectorStore.py](src/vectorStore.py#L1-L200) for index build and the conversion from distance to `score`.

**Next steps**
- **If you want:**: I can (a) run a local test for the query "Hi" and show the actual hits and scores, or (b) update the code to use cosine similarity (`IndexFlatIP`) and normalized embeddings and add a small script to rebuild the index.

---
If you'd like, tell me which next step to run and I will do it and report back with results.
