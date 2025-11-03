"""
vector_store.py — Embedding and FAISS Vector Store Management

This module embeds processed documents using Gemini embeddings
and stores them in a FAISS vector database for fast semantic retrieval.
"""

import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS  # ✅ updated import
from dotenv import load_dotenv

# Load .env file
load_dotenv()


def store_in_faiss(docs, index_name: str = "faiss_budget_index"):
    """
    Creates embeddings for the given documents and stores them in a FAISS index.

    Args:
        docs (List[Document]): List of processed LangChain Document objects.
        index_name (str): Directory name to save the FAISS index.

    Returns:
        FAISS: Vector store object containing all embeddings.
    """

    embedding_model_name = "models/text-embedding-004"
    print(f"🔹 Creating embeddings using: {embedding_model_name}")

    # Initialize the Gemini embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model_name)

    # Build FAISS vector store
    vectorstore = FAISS.from_documents(docs, embeddings)
    print(f"✅ FAISS index created with {len(docs)} documents.")

    # Save locally
    vectorstore.save_local(index_name)
    print(f"💾 FAISS index saved locally as '{index_name}/'")

    return vectorstore


def load_faiss(index_name: str = "faiss_budget_index"):
    """
    Loads an existing FAISS vector store from the local directory.

    Args:
        index_name (str): Directory name where FAISS index is stored.

    Returns:
        FAISS: Loaded vector store ready for retrieval.
    """

    embedding_model_name = "models/text-embedding-004"
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model_name)

    vectorstore = FAISS.load_local(
        index_name,
        embeddings,
        allow_dangerous_deserialization=True
    )
    print(f"📂 Loaded FAISS index from '{index_name}/'")
    return vectorstore


# Example usage (run directly)
if __name__ == "__main__":
    from splitter import split_documents
    from loader import load_budget_pdf_auto

    # Ensure API key is set
    os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

    # Load both years for combined embeddings
    pdfs = [("budget_speech_24_25.pdf", "2024-25"), ("budget_speech_25_26.pdf", "2025-26")]
    all_docs = []

    for path, label in pdfs:
        docs = load_budget_pdf_auto(path, label)
        all_docs.extend(docs)

    docs_ready = split_documents(all_docs)

    vectorstore = store_in_faiss(docs_ready, index_name="budget_faiss_index")
