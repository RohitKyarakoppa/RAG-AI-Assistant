import chromadb
from sentence_transformers import SentenceTransformer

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

def delete_document(filename):

    print(
        f"Removing old chunks for: {filename}"
    )

    try:

        collection.delete(
            where={
                "filename": filename
            }
        )

        print(
            f"Old chunks removed for {filename}"
        )

    except Exception as e:

        print(
            f"Could not remove old chunks: {e}"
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

    delete_document(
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