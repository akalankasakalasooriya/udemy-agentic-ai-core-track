import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

WEEK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WEEK))

from store import EMBEDDING_MODEL, PREPROCESSED, PRO_MODEL, azure_openai, clear, knowledge_base

AVERAGE_CHUNK_SIZE = 500
WORKERS = 3
EMBED_BATCH = 64

openai = azure_openai()
CHAT_OPTIONS = {} if PRO_MODEL.startswith("gpt-5") else {"temperature": 0}


class Result(BaseModel):
    page_content: str
    metadata: dict


class Chunk(BaseModel):
    headline: str = Field(
        description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query"
    )
    summary: str = Field(
        description="A few sentences summarizing the content of this chunk to answer common questions"
    )
    original_text: str = Field(
        description="The original text of this chunk from the provided document, exactly as is, not changed in any way"
    )

    def as_result(self, document):
        metadata = {"source": document["source"], "doc_type": document["doc_type"]}
        return Result(
            page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,
            metadata=metadata,
        )


class Chunks(BaseModel):
    chunks: list[Chunk]


def fetch_documents():
    documents = []
    for folder in sorted(path for path in knowledge_base.iterdir() if path.is_dir()):
        for file in sorted(folder.glob("*.md")):
            documents.append({
                "doc_type": folder.name,
                "source": str(file),
                "text": file.read_text(encoding="utf-8"),
            })
    print(f"Loaded {len(documents)} documents")
    return documents


def make_prompt(document):
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
You take a document and you split the document into overlapping chunks for a KnowledgeBase.

The document is from the shared drive of a company called Insurellm.
The document is of type: {document["doc_type"]}
The document has been retrieved from: {document["source"]}

A chatbot will use these chunks to answer questions about the company.
You should divide up the document as you see fit, being sure that the entire document is returned in the chunks - don't leave anything out.
This document should probably be split into {how_many} chunks, but you can have more or less as appropriate.
There should be overlap between the chunks as appropriate; typically about 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Together your chunks should represent the entire document with overlap.

Here is the document:

{document["text"]}

Respond with the chunks.
"""


def make_messages(document):
    return [{"role": "user", "content": make_prompt(document)}]


def process_document(document):
    response = openai.beta.chat.completions.parse(
        model=PRO_MODEL,
        messages=make_messages(document),
        response_format=Chunks,
        **CHAT_OPTIONS,
    )
    return [chunk.as_result(document) for chunk in response.choices[0].message.parsed.chunks]


def create_chunks(documents):
    chunks = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for index, result in enumerate(pool.map(process_document, documents), start=1):
            chunks.extend(result)
            if index % 25 == 0 or index == len(documents):
                print(f"Chunked {index} / {len(documents)} documents")
    return chunks


def embed(texts):
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        response = openai.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def create_embeddings(chunks):
    texts = [chunk.page_content for chunk in chunks]
    vectors = embed(texts)

    collection = clear(PREPROCESSED).get_or_create_collection(PREPROCESSED)
    collection.add(
        ids=[str(index) for index in range(len(chunks))],
        embeddings=vectors,
        documents=texts,
        metadatas=[chunk.metadata for chunk in chunks],
    )
    print(f"{collection.count()} vectors, {len(vectors[0])} dimensions, collection {PREPROCESSED}")
    return collection


def build():
    documents = fetch_documents()
    chunks = create_chunks(documents)
    print(f"Divided into {len(chunks)} chunks")
    return create_embeddings(chunks)


if __name__ == "__main__":
    build()
