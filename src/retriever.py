import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# LOAD EMBEDDING MODEL ONLY ONCE
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():

    print("Loading embedding model...")

    return SentenceTransformer(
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
# RETRIEVE DOCUMENTS
# --------------------------------------------------

def retrieve_documents(
    question,
    top_k=5
):

    model = load_embedding_model()

    # Convert question into embedding
    question_embedding = model.encode(
        question
    ).tolist()

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[
            question_embedding
        ],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return results