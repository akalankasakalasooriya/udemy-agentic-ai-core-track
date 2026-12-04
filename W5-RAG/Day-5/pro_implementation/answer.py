import sys
from pathlib import Path

from pydantic import BaseModel, Field

WEEK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WEEK))

from store import EMBEDDING_MODEL, PREPROCESSED, PRO_MODEL, azure_openai, client

from .ingest import Result

RETRIEVAL_K = 20
FINAL_K = 10

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""

RERANK_PROMPT = """
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
"""

REWRITE_PROMPT = """
You are in a conversation with a user, answering questions about the company Insurellm.
You are about to look up information in a Knowledge Base to answer the user's question.

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Respond only with a single, refined question that you will use to search the Knowledge Base.
It should be a VERY short specific question most likely to surface content. Focus on the question details.
Don't mention the company name unless it's a general question about the company.
IMPORTANT: Respond ONLY with the knowledgebase query, nothing else.
"""

openai = azure_openai()
CHAT_OPTIONS = {} if PRO_MODEL.startswith("gpt-5") else {"temperature": 0}


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


def clean_history(history):
    cleaned = []
    for message in history or []:
        if message.get("role") in ("user", "assistant") and isinstance(message.get("content"), str):
            cleaned.append({"role": message["role"], "content": message["content"]})
    return cleaned


def chat(messages):
    response = openai.chat.completions.create(model=PRO_MODEL, messages=messages, **CHAT_OPTIONS)
    return response.choices[0].message.content


def fetch_context_unranked(question, k=RETRIEVAL_K):
    vector = openai.embeddings.create(model=EMBEDDING_MODEL, input=[question]).data[0].embedding
    collection = client().get_collection(PREPROCESSED)
    results = collection.query(query_embeddings=[vector], n_results=k)
    return [
        Result(page_content=text, metadata=metadata)
        for text, metadata in zip(results["documents"][0], results["metadatas"][0])
    ]


def rerank(question, chunks):
    user_prompt = (
        f"The user has asked the following question:\n\n{question}\n\n"
        "Order all the chunks of text by relevance to the question, from most relevant to least relevant. "
        "Include all the chunk ids you are provided with, reranked.\n\n"
        "Here are the chunks:\n\n"
    )
    for index, chunk in enumerate(chunks, start=1):
        user_prompt += f"# CHUNK ID: {index}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."

    response = openai.beta.chat.completions.parse(
        model=PRO_MODEL,
        messages=[
            {"role": "system", "content": RERANK_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=RankOrder,
        **CHAT_OPTIONS,
    )
    order = []
    for number in response.choices[0].message.parsed.order:
        if 1 <= number <= len(chunks) and number not in order:
            order.append(number)
    order.extend(number for number in range(1, len(chunks) + 1) if number not in order)
    return [chunks[number - 1] for number in order]


def rewrite_query(question, history=None):
    prompt = REWRITE_PROMPT.format(history=clean_history(history), question=question)
    return chat([{"role": "system", "content": prompt}]).strip()


def merge_chunks(chunks, extra):
    merged = chunks[:]
    seen = {chunk.page_content for chunk in chunks}
    for chunk in extra:
        if chunk.page_content not in seen:
            merged.append(chunk)
            seen.add(chunk.page_content)
    return merged


def fetch_context(question, history=None):
    rewritten = rewrite_query(question, history)
    chunks = merge_chunks(
        fetch_context_unranked(question),
        fetch_context_unranked(rewritten),
    )
    return rerank(rewritten if history else question, chunks)[:FINAL_K]


def make_rag_messages(question, history, chunks):
    context = "\n\n".join(
        f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}" for chunk in chunks
    )
    return (
        [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
        + clean_history(history)
        + [{"role": "user", "content": question}]
    )


def answer_question(question, history=None):
    chunks = fetch_context(question, history)
    return chat(make_rag_messages(question, history, chunks)), chunks
