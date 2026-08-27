import chromadb
from sentence_transformers import SentenceTransformer

try:
    from src.chunker import create_chunks
except ImportError:
    from chunker import create_chunks



# --------------------------------------------------
# LOAD EMBEDDING MODEL ONCE
# --------------------------------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# --------------------------------------------------
# CHROMADB CLIENT
# --------------------------------------------------

client = chromadb.PersistentClient(
    path="data/chroma_db"
)


# --------------------------------------------------
# COLLECTION
# --------------------------------------------------

collection = client.get_or_create_collection(
    name="uploaded_documents"
)


# --------------------------------------------------
# DELETE OLD DOCUMENT CHUNKS
# --------------------------------------------------

def delete_document_chunks(filename):

    print(
        f"Deleting old chunks for: {filename}"
    )

    collection.delete(
        where={
            "filename": filename
        }
    )

    print(
        f"Old chunks deleted for: {filename}"
    )


# --------------------------------------------------
# CREATE VECTORSTORE
# --------------------------------------------------

def create_vectorstore(pdf_file):

    # ----------------------------------------------
    # GET FILE NAME
    # ----------------------------------------------

    filename = getattr(
        pdf_file,
        "name",
        "uploaded_document.pdf"
    )

    print(
        f"Processing document: {filename}"
    )


    # ----------------------------------------------
    # DELETE OLD CHUNKS
    # ----------------------------------------------

    delete_document_chunks(
        filename
    )


    # ----------------------------------------------
    # CREATE CHUNKS
    # ----------------------------------------------

    chunks = create_chunks(
        pdf_file
    )

    print(
        f"Creating embeddings for "
        f"{len(chunks)} chunks..."
    )


    # ----------------------------------------------
    # EXTRACT TEXT
    # ----------------------------------------------

    texts = [
        chunk["page_content"]
        for chunk in chunks
    ]


    # ----------------------------------------------
    # CREATE EMBEDDINGS
    # ----------------------------------------------

    embeddings = model.encode(
        texts,
        show_progress_bar=False
    ).tolist()


    # ----------------------------------------------
    # CREATE UNIQUE IDS
    # ----------------------------------------------

    ids = [
        f"{filename}_chunk_{i}"
        for i in range(
            len(chunks)
        )
    ]


    # ----------------------------------------------
    # CREATE METADATA
    # ----------------------------------------------

    metadatas = []

    for chunk in chunks:

        metadata = (
            chunk["metadata"].copy()
        )

        metadata["filename"] = filename

        metadatas.append(
            metadata
        )


    # ----------------------------------------------
    # STORE IN CHROMADB
    # ----------------------------------------------

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )


    print(
        f"Stored {len(chunks)} chunks "
        f"from {filename}."
    )


    return collection


def get_collection_stats():
    """Returns basic statistics about the vector store."""
    try:
        return {
            "total_chunks": collection.count()
        }
    except Exception:
        return {"total_chunks": 0}


def delete_all_chunks():
    """Deletes all chunks from the ChromaDB collection."""
    try:
        all_ids = collection.get()["ids"]
        if all_ids:
            collection.delete(ids=all_ids)
        return True
    except Exception as e:
        print(f"Error clearing collection: {e}")
        return False