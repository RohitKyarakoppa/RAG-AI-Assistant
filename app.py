import sys
import os
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# ADD PROJECT PATHS
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# --------------------------------------------------
# IMPORTS
# --------------------------------------------------
try:
    from src.document_hash import calculate_file_hash
    from src.document_manager import (
        load_document_metadata,
        save_document_metadata,
        delete_document_metadata,
        clear_all_metadata
    )
    from src.vectorstore import (
        create_vectorstore,
        delete_document_chunks,
        delete_all_chunks,
        get_collection_stats
    )
    from src.qa import ask_question
except ImportError:
    from document_hash import calculate_file_hash
    from document_manager import (
        load_document_metadata,
        save_document_metadata,
        delete_document_metadata,
        clear_all_metadata
    )
    from vectorstore import (
        create_vectorstore,
        delete_document_chunks,
        delete_all_chunks,
        get_collection_stats
    )
    from qa import ask_question


# --------------------------------------------------
# CUSTOM CSS STYLING
# --------------------------------------------------
st.markdown("""
<style>
    /* Main Background & Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Gradient Title */
    .hero-title {
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        display: inline-block;
    }
    
    .hero-subtitle {
        color: #6B7280;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    
    /* Status Badges */
    .status-badge-ready {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(16, 185, 129, 0.12);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .status-badge-waiting {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(245, 158, 11, 0.12);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.3);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    /* Document Card in Sidebar */
    .doc-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    
    /* Quick Prompt Cards */
    .suggestion-card {
        background: rgba(99, 102, 241, 0.05);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 10px;
        padding: 12px 16px;
        cursor: pointer;
        transition: all 0.2s ease;
        margin-bottom: 8px;
    }
    .suggestion-card:hover {
        background: rgba(99, 102, 241, 0.12);
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    /* Source Chunk Box */
    .source-box {
        background: rgba(243, 244, 246, 0.08);
        border-left: 3px solid #6366F1;
        border-radius: 6px;
        padding: 10px 14px;
        margin: 8px 0;
        font-size: 0.9rem;
    }
    
    /* Metric Card */
    .metric-container {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 12px;
        text-align: center;
    }
    
    /* Sidebar Headers */
    .sidebar-header {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9CA3AF;
        margin-top: 1.2rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_processed" not in st.session_state:
    st.session_state.document_processed = False

if "document_names" not in st.session_state:
    st.session_state.document_names = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# Auto-sync active documents from metadata on first load
metadata_cache = load_document_metadata()
if metadata_cache and not st.session_state.document_names:
    st.session_state.document_names = list(metadata_cache.keys())
    st.session_state.document_processed = True

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown("### 🤖 **RAG Engine Pro**")
    st.caption("Powered by ChromaDB & Groq LLMs")
    st.markdown("---")

    # 1. DOCUMENT UPLOAD
    st.markdown('<div class="sidebar-header">📂 Document Upload</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF documents to chat with"
    )

    if uploaded_files:
        if st.button("🚀 Process & Index Documents", use_container_width=True, type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()

            processed_files = []
            skipped_files = []
            previous_metadata = load_document_metadata()
            total_files = len(uploaded_files)

            try:
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing ({idx+1}/{total_files}): {uploaded_file.name}")
                    current_hash = calculate_file_hash(uploaded_file)

                    # Check if unchanged
                    if (uploaded_file.name in previous_metadata and 
                        previous_metadata[uploaded_file.name].get("file_hash") == current_hash):
                        skipped_files.append(uploaded_file.name)
                    else:
                        create_vectorstore(uploaded_file)
                        save_document_metadata(uploaded_file.name, current_hash)
                        processed_files.append(uploaded_file.name)

                    progress_bar.progress((idx + 1) / total_files)

                all_names = processed_files + skipped_files
                if all_names:
                    st.session_state.document_processed = True
                    existing = st.session_state.document_names
                    st.session_state.document_names = list(dict.fromkeys(existing + all_names))

                status_text.empty()
                progress_bar.empty()

                if processed_files:
                    st.success(f"✅ {len(processed_files)} document(s) indexed!")
                    st.session_state.messages = []  # reset chat for new docs
                if skipped_files:
                    st.info(f"⏭️ {len(skipped_files)} unchanged document(s) skipped.")

                st.rerun()

            except Exception as e:
                st.error(f"❌ Error during indexing: {e}")

    st.markdown("---")

    # 2. ACTIVE DOCUMENTS LIST
    st.markdown('<div class="sidebar-header">📚 Active Documents</div>', unsafe_allow_html=True)
    if st.session_state.document_names:
        for doc_name in st.session_state.document_names:
            col_d1, col_d2 = st.columns([0.8, 0.2])
            with col_d1:
                st.markdown(f"📄 **{doc_name}**")
            with col_d2:
                if st.button("🗑️", key=f"del_{doc_name}", help=f"Remove {doc_name}"):
                    delete_document_chunks(doc_name)
                    delete_document_metadata(doc_name)
                    st.session_state.document_names.remove(doc_name)
                    if not st.session_state.document_names:
                        st.session_state.document_processed = False
                    st.toast(f"Removed {doc_name}", icon="🗑️")
                    st.rerun()
    else:
        st.caption("No documents indexed yet. Upload a PDF to begin.")

    st.markdown("---")

    # 3. RAG & MODEL CONFIGURATION
    st.markdown('<div class="sidebar-header">⚙️ Configuration</div>', unsafe_allow_html=True)
    
    with st.expander("🛠️ Advanced Settings", expanded=False):
        model_options = [
            "openai/gpt-oss-20b",
            "qwen/qwen3.6-27b",
            "groq/compound-mini",
            "allam-2-7b"
        ]
        selected_model = st.selectbox("LLM Model", options=model_options, index=0)
        top_k = st.slider("Context Chunks (top_k)", min_value=1, max_value=10, value=5, help="Number of relevant document chunks retrieved")
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.05, help="0 = Strict factual, 1 = Creative")
        show_sources = st.toggle("Show Source Citations", value=True, help="Display retrieved chunks under responses")

    st.markdown("---")

    # 4. SYSTEM STATS
    st.markdown('<div class="sidebar-header">📊 Engine Metrics</div>', unsafe_allow_html=True)
    stats = get_collection_stats()
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Documents", len(st.session_state.document_names))
    with c2:
        st.metric("Vector Chunks", stats.get("total_chunks", 0))

    st.markdown("---")

    # 5. ACTIONS
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.toast("Chat history cleared!", icon="🧹")
        st.rerun()

    if st.button("⚠️ Reset All Data", use_container_width=True):
        delete_all_chunks()
        clear_all_metadata()
        st.session_state.messages = []
        st.session_state.document_names = []
        st.session_state.document_processed = False
        st.toast("All indexed documents & data cleared!", icon="🔄")
        st.rerun()

# Set fallback config values if expander wasn't opened
if "selected_model" not in locals():
    selected_model = "openai/gpt-oss-20b"
if "top_k" not in locals():
    top_k = 5
if "temperature" not in locals():
    temperature = 0.0
if "show_sources" not in locals():
    show_sources = True

# --------------------------------------------------
# MAIN CHAT VIEW
# --------------------------------------------------

# Header Area
header_col1, header_col2 = st.columns([0.75, 0.25])
with header_col1:
    st.markdown('<div class="hero-title">🤖 RAG AI Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Ask questions, verify facts, and extract intelligence from your uploaded PDFs with semantic retrieval.</div>', unsafe_allow_html=True)

with header_col2:
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    if st.session_state.document_processed:
        st.markdown('<div class="status-badge-ready">🟢 Ready • ' + f'{len(st.session_state.document_names)} Doc(s)</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-badge-waiting">⚪ Awaiting Documents</div>', unsafe_allow_html=True)

st.markdown("---")

# --------------------------------------------------
# STARTER SUGGESTIONS (when documents are present)
# --------------------------------------------------
if st.session_state.document_processed and len(st.session_state.messages) == 0:
    st.markdown("##### 💡 **Quick Questions to get started:**")
    sq1, sq2 = st.columns(2)
    with sq1:
        if st.button("📄 Summarize the key highlights of this document", use_container_width=True):
            st.session_state.pending_question = "Summarize the key highlights and summary of this document."
            st.rerun()
        if st.button("🎓 What are the educational qualifications & CGPA / grades?", use_container_width=True):
            st.session_state.pending_question = "What are the educational qualifications, college/school details, and CGPA or grades mentioned in this document?"
            st.rerun()
    with sq2:
        if st.button("💼 What are the technical skills, tools & projects?", use_container_width=True):
            st.session_state.pending_question = "What technical skills, tools, programming languages, and projects are mentioned?"
            st.rerun()
        if st.button("🏆 List any certifications, awards, or contact details", use_container_width=True):
            st.session_state.pending_question = "List any certifications, achievements, awards, and contact details found in the document."
            st.rerun()

elif not st.session_state.document_processed:
    # Empty Guide
    st.info("👋 **Welcome! Get started in 3 simple steps:**\n\n"
            "1. **Upload your PDF(s)** using the sidebar on the left.\n"
            "2. Click **'🚀 Process & Index Documents'** to generate semantic embeddings.\n"
            "3. **Ask any question** below and get instant, verifiable answers with exact source citations!")

# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------
for message in st.session_state.messages:
    if message["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(message["content"])
            
            # Show sources expander if available
            sources = message.get("sources", [])
            if show_sources and sources:
                with st.expander(f"📌 Retrieved Source Evidence ({len(sources)} chunks)", expanded=False):
                    for s in sources:
                        page_str = f"Page {s.get('page')}" if s.get('page') else "Document"
                        file_str = s.get('filename', 'PDF')
                        st.markdown(f"**Chunk #{s['chunk_id']}** • `{file_str}` • *{page_str}*")
                        st.markdown(f"> {s['content']}")
                        st.markdown("---")

# --------------------------------------------------
# CHAT INPUT & EXECUTION
# --------------------------------------------------
user_query = st.chat_input("Ask a question about your uploaded documents...")

# Check if triggered by button or typed input
active_question = None
if st.session_state.pending_question:
    active_question = st.session_state.pending_question
    st.session_state.pending_question = None
elif user_query:
    active_question = user_query

if active_question:
    if not st.session_state.document_processed:
        st.warning("⚠️ Please upload and process at least one PDF document first in the sidebar.")
    else:
        # Display User Message
        with st.chat_message("user", avatar="👤"):
            st.markdown(active_question)
        
        st.session_state.messages.append({
            "role": "user",
            "content": active_question
        })

        # Process Assistant Response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔍 Searching ChromaDB vector store and reasoning with Groq LLM..."):
                try:
                    result = ask_question(
                        question=active_question,
                        top_k=top_k,
                        model_name=selected_model,
                        temperature=temperature,
                        return_sources=True
                    )
                    
                    answer_text = result["answer"]
                    sources = result.get("sources", [])

                    st.markdown(answer_text)

                    if show_sources and sources:
                        with st.expander(f"📌 Retrieved Source Evidence ({len(sources)} chunks)", expanded=False):
                            for s in sources:
                                page_str = f"Page {s.get('page')}" if s.get('page') else "Document"
                                file_str = s.get('filename', 'PDF')
                                st.markdown(f"**Chunk #{s['chunk_id']}** • `{file_str}` • *{page_str}*")
                                st.markdown(f"> {s['content']}")
                                st.markdown("---")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer_text,
                        "sources": sources
                    })

                except Exception as e:
                    err_msg = f"❌ Error generating answer: {e}"
                    st.error(err_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": err_msg,
                        "sources": []
                    })