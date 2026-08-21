import os
import sys

import streamlit as st


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="centered"
)


# --------------------------------------------------
# ADD SRC TO PYTHON PATH
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

SRC_DIR = os.path.join(
    BASE_DIR,
    "src"
)

if SRC_DIR not in sys.path:
    sys.path.insert(
        0,
        SRC_DIR
    )


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🤖 RAG AI Assistant")

st.write(
    "Upload a company PDF and ask questions about it."
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


if "document_processed" not in st.session_state:
    st.session_state.document_processed = False


if "document_name" not in st.session_state:
    st.session_state.document_name = None


# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

st.subheader("📄 Upload Company Document")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)


# --------------------------------------------------
# PROCESS DOCUMENT
# --------------------------------------------------

if uploaded_file is not None:

    if st.button("Process Document"):

        with st.spinner(
            "Processing document..."
        ):

            try:

                from vectorstore import (
                    create_vectorstore
                )

                create_vectorstore(
                    uploaded_file
                )

                st.session_state.document_processed = True

                st.session_state.document_name = (
                    uploaded_file.name
                )

                st.session_state.messages = []

                st.success(
                    f"✅ {uploaded_file.name} "
                    "processed successfully!"
                )

            except Exception as e:

                st.session_state.document_processed = False

                st.error(
                    "Error while processing document."
                )

                st.exception(e)


# --------------------------------------------------
# CURRENT DOCUMENT
# --------------------------------------------------

if st.session_state.document_processed:

    st.info(
        f"📄 Current document: "
        f"{st.session_state.document_name}"
    )


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )


# --------------------------------------------------
# QUESTION INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about the uploaded document..."
)


# --------------------------------------------------
# ANSWER QUESTION
# --------------------------------------------------

if question:

    if not st.session_state.document_processed:

        st.warning(
            "⚠️ Please upload and process "
            "a PDF first."
        )

    else:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching document and "
                "generating answer..."
            ):

                try:

                    from qa import ask_question

                    answer = ask_question(
                        question
                    )

                    st.write(answer)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:

                    st.error(
                        "Error while generating answer."
                    )

                    st.exception(e)