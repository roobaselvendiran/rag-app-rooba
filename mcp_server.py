"""
MCP server that exposes your RAG app's document Q&A as a tool any
MCP-compatible client (Claude Desktop, Claude Code, etc.) can call.

Install:
    pip install "mcp[cli]"

Run directly for testing:
    mcp dev mcp_server.py

Install into Claude Desktop:
    mcp install mcp_server.py --name "Document Q&A"
"""
import os

import anthropic
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from rag.llm import generate_answer
from rag.vectorstore import VectorStore

load_dotenv()

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
TOP_K = int(os.getenv("TOP_K", "5"))

# Reuse the same vector store your FastAPI app already writes to —
# anything uploaded through the web UI is immediately searchable here too.
vector_store = VectorStore(persist_dir=CHROMA_DIR, embedding_model=EMBEDDING_MODEL)
claude_client = anthropic.Anthropic()

mcp = FastMCP("Document Q&A")


@mcp.tool()
def search_documents(question: str) -> str:
    """Answer a question using only the content of the user's uploaded documents.

    Use this whenever the user asks something that might be answered by their
    own uploaded PDFs, Word docs, spreadsheets, or presentations — not general
    knowledge questions.
    """
    if vector_store.document_count() == 0:
        return "No documents have been uploaded yet."

    chunks = vector_store.query(question, top_k=TOP_K)
    answer = generate_answer(claude_client, CLAUDE_MODEL, question, chunks)

    sources = ", ".join(
        f"{c['metadata'].get('source')} (p.{c['metadata'].get('page')})"
        for c in chunks
    )
    return f"{answer}\n\nSources: {sources}"


@mcp.tool()
def list_documents() -> str:
    """List the documents currently available to search."""
    sources = vector_store.list_sources()
    if not sources:
        return "No documents uploaded yet."
    return "\n".join(f"- {s}" for s in sources)


if __name__ == "__main__":
    mcp.run()
