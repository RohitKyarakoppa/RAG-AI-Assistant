import os
import time

from dotenv import load_dotenv
from google import genai

from retriever import retrieve_documents


# --------------------------------------------------
# LOAD API KEY
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found in .env file"
    )


# --------------------------------------------------
# GEMINI CLIENT
# --------------------------------------------------

client = genai.Client(
    api_key=api_key
)


# --------------------------------------------------
# GEMINI GENERATION WITH RETRY
# --------------------------------------------------

def generate_answer(prompt):

    models = [
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash"
    ]

    last_error = None

    for model in models:

        for attempt in range(3):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                if response.text:
                    return response.text

            except Exception as e:

                last_error = e

                error_text = str(e)

                if "503" in error_text:

                    wait_time = 3 * (attempt + 1)

                    time.sleep(wait_time)

                    continue

                break

    raise RuntimeError(
        f"Gemini API is temporarily unavailable. "
        f"Please try again later.\n\n"
        f"Last error: {last_error}"
    )


# --------------------------------------------------
# ASK QUESTION
# --------------------------------------------------

def ask_question(question):

    # Retrieve relevant document chunks
    results = retrieve_documents(
        question,
        top_k=3
    )

    documents = results.get(
        "documents",
        []
    )

    if not documents or not documents[0]:

        return (
            "I don't know based on the "
            "provided document."
        )

    # Combine retrieved chunks
    context = "\n\n".join(
        documents[0]
    )

    # RAG prompt
    prompt = f"""
You are a helpful RAG assistant.

Answer the user's question using ONLY
the provided context.

Do not use outside knowledge.

If the answer is not present in the
context, say exactly:

"I don't know based on the provided document."

Context:
{context}

Question:
{question}

Answer:
"""

    # Generate answer
    answer = generate_answer(prompt)

    return answer


# --------------------------------------------------
# TEST FROM TERMINAL
# --------------------------------------------------

if __name__ == "__main__":

    question = input(
        "Enter your question: "
    )

    answer = ask_question(
        question
    )

    print("\nAnswer:")
    print(answer)