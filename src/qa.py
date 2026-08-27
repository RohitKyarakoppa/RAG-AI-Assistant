import os
from dotenv import load_dotenv
from groq import Groq

try:
    from src.retriever import retrieve_documents
except ImportError:
    from retriever import retrieve_documents


# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Fallback to streamlit secrets if running on Streamlit Community Cloud
if not GROQ_API_KEY:
    try:
        import streamlit as st
        GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment or secrets")


# Create Groq client
client = Groq(api_key=GROQ_API_KEY)



def ask_question(
    question: str,
    top_k: int = 5,
    model_name: str = "openai/gpt-oss-20b",
    temperature: float = 0.0,
    return_sources: bool = False
):
    """
    Retrieves context from ChromaDB and queries Groq LLM.
    Returns string answer if return_sources=False, or dict {'answer': str, 'sources': list} if return_sources=True.
    """
    print(f"[1] Query: '{question}' (top_k={top_k}, model={model_name})")

    # -----------------------------------------
    # Retrieve relevant document chunks
    # -----------------------------------------
    print("[2] Searching ChromaDB...")
    results = retrieve_documents(question, top_k=top_k)
    print("[3] Retrieval completed.")

    documents = results.get("documents", [[]])[0] if results.get("documents") else []
    metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
    distances = results.get("distances", [[]])[0] if results.get("distances") else []

    sources = []
    for i, doc in enumerate(documents):
        meta = metadatas[i] if i < len(metadatas) else {}
        dist = distances[i] if i < len(distances) else None
        sources.append({
            "chunk_id": i + 1,
            "content": doc,
            "filename": meta.get("filename", meta.get("source", "Document")),
            "page": meta.get("page", 1),
            "distance": dist
        })

    context = "\n\n--- Next Chunk ---\n\n".join(documents) if documents else "No relevant document chunks found."
    print("[4] Context created with", len(documents), "chunks.")

    # -----------------------------------------
    # Prompt
    # -----------------------------------------
    system_prompt = (
        "You are an expert, accurate RAG (Retrieval-Augmented Generation) AI Assistant. "
        "Your task is to answer the user's question clearly and concisely based STRICTLY on the provided document context. "
        "If the answer cannot be found in the context, explicitly state: 'I couldn't find this information in the uploaded documents.' "
        "Do not hallucinate or make up facts. Format your response cleanly using markdown."
    )

    user_prompt = f"""DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Please provide a precise, well-structured response based ONLY on the context above:"""

    # -----------------------------------------
    # Send to Groq
    # -----------------------------------------
    print(f"[5] Sending request to Groq model {model_name}...")
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=temperature,
        )
        print("[6] Groq response received.")
        answer_text = response.choices[0].message.content

    except Exception as e:
        print("[ERROR] Groq:", e)
        # Fallback to standard model if custom model fails
        if model_name != "openai/gpt-oss-20b":
            try:
                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.0,
                )
                answer_text = response.choices[0].message.content
            except Exception as e2:
                answer_text = f"⚠️ Groq request failed: {e2}"
        else:
            answer_text = f"⚠️ Groq request failed: {e}"

    if return_sources:
        return {
            "answer": answer_text,
            "sources": sources
        }
    return answer_text


# -----------------------------------------
# Test directly
# -----------------------------------------
if __name__ == "__main__":
    question = input("Enter your question: ")
    res = ask_question(question, return_sources=True)
    print("\nAnswer:\n", res["answer"])
    print("\nSources:\n", len(res["sources"]), "chunks retrieved")