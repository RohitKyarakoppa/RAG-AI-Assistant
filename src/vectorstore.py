import os
import chromadb

from sentence_transformers import SentenceTransformer
from chunker import create_chunks


def create_vectorstore(pdf_file):

    chunks = create_chunks(pdf_file)

    if not chunks:
        raise ValueError(
            "No readable text was found in the PDF."
        )

    print(
        f"Creating embeddings for {len(chunks)} chunks..."
    )

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    texts = [
        chunk["page_content"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        show_progress_bar=False
    ).tolist()

    os.makedirs(
        "data/chroma_db",
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path="data/chroma_db"
    )

    collection_name = "uploaded_document"

    try:
        client.delete_collection(
            collection_name
        )
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name
    )

    ids = [
        f"chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in chunks
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(
        f"Stored {len(chunks)} chunks in ChromaDB."
    )

    return collection