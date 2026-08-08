import os
from dotenv import load_dotenv
from vectorStore import FaissVectorStore
from langchain_openai import ChatOpenAI

load_dotenv()

class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "openai/gpt-4o-mini"):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()

        openrouter_api_key = "sk-rj-or-v1-1cee014d83fe07a39b3f0dddbdf08e17ddd79d57194c14d349f5079b9dbdf849"
        if not openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is not set. Add it to your environment or .env file.")

        self.llm = ChatOpenAI(
            model=llm_model,
            openai_api_key=openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.2,
        )
        print(f"[INFO] OpenRouter LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5, similarity_threshold: float = 0.2) -> str:
        results = self.vectorstore.query(query, top_k=top_k)
        # sort by descending score (higher is more similar)
        results = sorted([r for r in results if r.get("score") is not None], key=lambda x: x["score"], reverse=True)
        # filter out low-similarity hits
        filtered = [r for r in results if r["score"] >= similarity_threshold]
        if not filtered:
            return "No relevant documents found."
        texts = [r["metadata"].get("text", "") for r in filtered if r["metadata"]]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = f"""You are a helpful assistant. Use the provided context to answer the user's question.
If the context is irrelevant to the user's message (e.g., greetings, general chatter), ignore the context completely and respond naturally.

Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        response = self.llm.invoke(prompt)
        return response.content

# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "what is part per million formula?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)