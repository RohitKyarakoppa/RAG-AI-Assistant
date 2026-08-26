import sys
import os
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
    sys.path.insert(0, SRC_DIR)


# --------------------------------------------------
# IMPORT DOCUMENT MANAGEMENT
# --------------------------------------------------

from document_hash import calculate_file_hash

from document_manager import (
    load_document_metadata,
    save_document_metadata
)


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🤖 RAG AI Assistant")

st.write(
    "Upload one or more PDF documents and ask questions "
    "about their content."
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_processed" not in st.session_state:
    st.session_state.document_processed = False

if "document_names" not in st.session_state:
    st.session_state.document_names = []


# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

st.subheader("📄 Upload Documents")

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# --------------------------------------------------
# PROCESS DOCUMENTS
# --------------------------------------------------

if uploaded_files:

    if st.button("🚀 Process Documents"):

        with st.spinner("Processing documents..."):

            try:

                from src.vectorstore import create_vectorstore

                processed_files = []
                skipped_files = []

                # Load existing metadata once
                previous_metadata = load_document_metadata()

                # ------------------------------------------
                # PROCESS EACH PDF
                # ------------------------------------------

                for uploaded_file in uploaded_files:

                    st.write(
                        f"📄 Checking: {uploaded_file.name}"
                    )

                    # Calculate hash
                    current_hash = calculate_file_hash(
                        uploaded_file
                    )

                    # --------------------------------------
                    # CHECK EXISTING DOCUMENT
                    # --------------------------------------

                    document_is_same = (
                        uploaded_file.name in previous_metadata
                        and
                        previous_metadata[
                            uploaded_file.name
                        ].get("file_hash") == current_hash
                    )

                    # --------------------------------------
                    # UNCHANGED DOCUMENT
                    # --------------------------------------

                    if document_is_same:

                        skipped_files.append(
                            uploaded_file.name
                        )

                        st.info(
                            f"⏭️ {uploaded_file.name} "
                            "is unchanged. Skipping indexing."
                        )

                        continue

                    # --------------------------------------
                    # NEW OR MODIFIED DOCUMENT
                    # --------------------------------------

                    st.info(
                        f"🔄 Processing {uploaded_file.name}..."
                    )

                    create_vectorstore(
                        uploaded_file
                    )

                    # Save metadata
                    save_document_metadata(
                        uploaded_file.name,
                        current_hash
                    )

                    processed_files.append(
                        uploaded_file.name
                    )

                # ------------------------------------------
                # UPDATE SESSION STATE
                # ------------------------------------------

                all_names = (
                    processed_files
                    + skipped_files
                )

                if all_names:

                    st.session_state.document_processed = True

                    # Keep previously processed documents
                    existing_names = (
                        st.session_state.document_names
                    )

                    combined_names = (
                        existing_names
                        + all_names
                    )

                    # Remove duplicates
                    st.session_state.document_names = list(
                        dict.fromkeys(combined_names)
                    )

                # ------------------------------------------
                # CLEAR CHAT WHEN NEW DOCUMENT ADDED
                # ------------------------------------------

                if processed_files:

                    st.session_state.messages = []

                # ------------------------------------------
                # SUCCESS MESSAGE
                # ------------------------------------------

                if processed_files:

                    st.success(
                        f"✅ {len(processed_files)} "
                        "document(s) processed successfully!"
                    )

                if skipped_files:

                    st.info(
                        f"⏭️ {len(skipped_files)} "
                        "unchanged document(s) skipped."
                    )

            except Exception as e:

                st.error(
                    "❌ Error while processing documents."
                )

                st.exception(e)


# --------------------------------------------------
# CURRENT DOCUMENTS
# --------------------------------------------------

if st.session_state.document_processed:

    st.subheader("📚 Current Documents")

    for filename in st.session_state.document_names:

        st.info(
            f"📄 {filename}"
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
    "Ask a question about the uploaded documents..."
)


# --------------------------------------------------
# ANSWER QUESTION
# --------------------------------------------------

if question:

    if not st.session_state.document_processed:

        st.warning(
            "⚠️ Please upload and process at least "
            "one PDF first."
        )

    else:

        # ------------------------------------------
        # USER MESSAGE
        # ------------------------------------------

        with st.chat_message("user"):

            st.write(question)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        # ------------------------------------------
        # ASSISTANT RESPONSE
        # ------------------------------------------

        with st.chat_message("assistant"):

            with st.spinner(
                "🔍 Searching documents and generating answer..."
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
                        "❌ Error while generating answer."
                    )

                    st.exception(e)