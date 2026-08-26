import os
from dotenv import load_dotenv
from groq import Groq

from src.retriever import retrieve_documents


# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")


# Create Groq client
client = Groq(api_key=GROQ_API_KEY)


def ask_question(question):

    print("[1] Starting question...")

    # -----------------------------------------
    # Retrieve relevant document chunks
    # -----------------------------------------

    print("[2] Searching ChromaDB...")

    results = retrieve_documents(
        question,
        top_k=5
    )

    print("[3] Retrieval completed.")

    # -----------------------------------------
    # Create context
    # -----------------------------------------

    documents = results.get("documents", [[]])[0]

    context = "\n\n".join(documents)

    print("[4] Context created.")

    # -----------------------------------------
    # Prompt
    # -----------------------------------------

    prompt = f"""
You are a helpful RAG AI assistant.

Answer the user's question using ONLY the information
provided in the context below.

If the answer is not present in the context, say:

"I don't know based on the provided documents."

Do not make up information.

Context:
{context}

Question:
{question}

Answer:
"""

    # -----------------------------------------
    # Send to Groq
    # -----------------------------------------

    print("[5] Sending request to Groq...")

    try:

        response = client.chat.completions.create(

            model="openai/gpt-oss-20b",

            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful document question-answering assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0

        )

        print("[6] Groq response received.")

        return response.choices[0].message.content

    except Exception as e:

        print("[ERROR] Groq:", e)

        return f"""
⚠️ Groq request failed.

Error:
{e}
"""


# -----------------------------------------
# Test directly
# -----------------------------------------

if __name__ == "__main__":

    question = input("Enter your question: ")

    answer = ask_question(question)

    print("\nAnswer:")
    print(answer)