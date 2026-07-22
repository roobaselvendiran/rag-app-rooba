"""Claude wrapper: assembles retrieved context into a prompt and generates an answer."""
import anthropic

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the \
provided document excerpts. Follow these rules:

1. Base your answer strictly on the excerpts given below. Do not use outside knowledge.
2. If the excerpts don't contain enough information to answer, say so clearly \
instead of guessing.
3. When you use information from an excerpt, cite it inline like [Source: filename, page N].
4. Be concise and direct."""


def build_context_block(chunks: list[dict]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt."""
    parts = []
    for chunk in chunks:
        meta = chunk["metadata"]
        label = f"{meta.get('source', 'unknown')}, page {meta.get('page', '?')}"
        parts.append(f"[Source: {label}]\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


def generate_answer(
    client: anthropic.Anthropic,
    model: str,
    question: str,
    chunks: list[dict],
) -> str:
    """Call Claude with the retrieved context and return the generated answer."""
    if not chunks:
        return (
            "I couldn't find any relevant information in the uploaded documents "
            "to answer that question."
        )

    context_block = build_context_block(chunks)
    user_message = (
        f"Document excerpts:\n\n{context_block}\n\n"
        f"---\n\nQuestion: {question}"
    )

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    # Concatenate text blocks (a response could contain multiple content blocks)
    return "".join(
        block.text for block in response.content if block.type == "text"
    )
def generate_web_answer(
    client: anthropic.Anthropic,
    model: str,
    question: str,
) -> dict:
    """Answer a question using Claude's built-in web search tool, instead of
    the uploaded documents. Returns the answer text plus the list of sources
    Claude actually cited, so the UI can show them the same way document
    citations are shown.
    """
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": question}],
        tools=[{"type": "web_search_20250305", "name": "web_search"}],
    )

    answer_parts = []
    sources = []
    seen_urls = set()

    for block in response.content:
        if block.type == "text":
            answer_parts.append(block.text)
            # Web search results attach citations to text blocks
            for citation in getattr(block, "citations", None) or []:
                url = getattr(citation, "url", None)
                title = getattr(citation, "title", None) or url
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({"title": title, "url": url})

    return {
        "answer": "".join(answer_parts),
        "sources": sources,
    }