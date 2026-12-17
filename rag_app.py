
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")


# ==========================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multi-PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 3. INITIALIZE SESSION STATE
# ==========================================

if "store" not in st.session_state:
    st.session_state.store = None

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "upload_status" not in st.session_state:
    st.session_state.upload_status = "No documents uploaded yet."


# ==========================================
# 4. CHECK API KEY
# ==========================================

if not API_KEY:
    st.error(
        "OpenAI API key not found. "
        "Please configure OPENAI_API_KEY in your .env file."
    )
    st.stop()


# ==========================================
# 5. CUSTOM USER INTERFACE
# ==========================================

st.title("📚 Multi-PDF RAG Assistant")

st.markdown(
    """
    ### Ask questions across multiple PDF documents.

    Upload your PDFs, build your knowledge base,
    and get answers with page-level source references.
    """
)

st.divider()


# ==========================================
# 6. PROFESSIONAL SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📚 Project Information")

    st.caption("Your personal document question-answering assistant.")

    st.divider()

    st.subheader("Project Details")

    st.write("**Project:** Multi-PDF RAG Assistant")
    st.write("**Framework:** LangChain")
    st.write("**Frontend:** Streamlit")
    st.write("**Vector Database:** FAISS")
    st.write("**LLM:** GPT-4o-mini")
    st.write("**Embeddings:** text-embedding-3-small")

    st.divider()

    st.subheader("⚙️ RAG Settings")

    # Allow users to select the number of retrieved chunks
    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=6,
        help="Controls how many relevant passages FAISS retrieves."
    )

    st.divider()

    st.subheader("📊 Document Status")

    if st.session_state.store is not None:

        st.success("Knowledge base ready")

        st.metric(
            "Total Documents",
            len(st.session_state.indexed_files)
        )

        st.metric(
            "Total Chunks",
            st.session_state.chunk_count
        )

    else:

        st.warning("No documents indexed yet.")

    st.divider()

    st.subheader("📄 Uploaded Documents")

    if st.session_state.indexed_files:

        for filename in st.session_state.indexed_files:
            st.write(f"📄 {filename}")

    else:

        st.caption("Your uploaded documents will appear here.")

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):

        st.session_state.chat_history = []
        st.rerun()


# ==========================================
# 7. MULTIPLE PDF UPLOAD
# ==========================================

st.subheader("Step 1: Upload your PDF documents")

uploaded_files = st.file_uploader(
    "Choose multiple PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    st.success(
        f"{len(uploaded_files)} PDF document(s) selected."
    )

    for file in uploaded_files:
        st.write(f"📄 {file.name}")


# ==========================================
# 8. PROCESS AND INDEX ALL PDFS
# ==========================================

if st.button("🚀 Upload Your Files", type="primary"):

    if not uploaded_files:

        st.warning("Please upload at least one PDF.")

    else:

        try:

            all_documents = []

            progress_bar = st.progress(0)

            status_text = st.empty()

            total_files = len(uploaded_files)

            # Read every uploaded PDF
            for index, uploaded_file in enumerate(uploaded_files):

                status_text.info(
                    f"Reading document: {uploaded_file.name}"
                )

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                try:

                    loader = PyPDFLoader(temp_path)

                    documents = loader.load()

                    # Preserve original filename and page number
                    for document in documents:

                        document.metadata["source"] = (
                            uploaded_file.name
                        )

                        document.metadata["page_number"] = (
                            int(document.metadata.get("page", 0)) + 1
                        )

                    all_documents.extend(documents)

                finally:

                    Path(temp_path).unlink(missing_ok=True)

                progress_bar.progress(
                    (index + 1) / total_files
                )

            if not all_documents:

                st.error("No readable PDF pages were found.")
                st.stop()

            # Split PDF text into chunks
            status_text.info("Splitting documents into chunks...")

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150
            )

            chunks = text_splitter.split_documents(
                all_documents
            )

            if not chunks:

                st.error("No text chunks could be created.")
                st.stop()

            # Create embeddings
            status_text.info("Creating document embeddings...")

            embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small"
            )

            # Store all chunks in one FAISS database
            vector_store = FAISS.from_documents(
                chunks,
                embeddings
            )

            # Save in Streamlit session state
            st.session_state.store = vector_store

            st.session_state.chunk_count = len(chunks)

            st.session_state.indexed_files = [
                file.name for file in uploaded_files
            ]

            st.session_state.chat_history = []

            st.session_state.upload_status = "Documents indexed successfully."

            progress_bar.progress(100)

            status_text.success(
                "All documents processed successfully!"
            )

            st.success("Knowledge base created successfully!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Documents Uploaded",
                    len(st.session_state.indexed_files)
                )

            with col2:
                st.metric(
                    "Total Chunks Indexed",
                    st.session_state.chunk_count
                )

        except Exception as e:

            st.session_state.upload_status = "Document processing failed."

            st.error(f"Error while processing PDFs: {e}")


# ==========================================
# 9. DOCUMENT UPLOAD STATUS
# ==========================================

st.divider()

st.subheader("📊 Document Upload Status")

st.write(st.session_state.upload_status)

if st.session_state.store is not None:

    st.success("Your documents are ready for questions.")

else:

    st.info("Upload your PDFs and build the knowledge base to continue.")


# ==========================================
# 10. QUESTION AND ANSWER SECTION
# ==========================================

st.divider()

st.subheader("Step 2: Ask your question")

if st.session_state.store is not None:

    st.caption(
        "Ask questions based on the information available "
        "in your uploaded PDF documents."
    )

    # Receive a question from the user
    question = st.chat_input(
        "Ask something about your PDF documents..."
    )

    if question:

        # Save user question in chat history
        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": question
            }
        )

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                # Retrieve relevant chunks from FAISS
                retriever = st.session_state.store.as_retriever(
                    search_kwargs={"k": top_k}
                )

                relevant_docs = retriever.invoke(question)

                if not relevant_docs:

                    answer = (
                        "No relevant information was found "
                        "in the uploaded documents."
                    )

                    sources = []
                    passages = []

                else:

                    context_parts = []
                    sources = []
                    passages = []

                    # Prepare retrieved document context
                    for index, document in enumerate(
                        relevant_docs,
                        start=1
                    ):

                        filename = document.metadata.get(
                            "source",
                            "Unknown file"
                        )

                        page_number = document.metadata.get(
                            "page_number",
                            "Unknown"
                        )

                        context_parts.append(
                            f"""
                            [Source {index}]
                            File: {filename}
                            Page: {page_number}
                            Content: {document.page_content}
                            """
                        )

                        sources.append(
                            (filename, page_number, index)
                        )

                        passages.append(
                            {
                                "index": index,
                                "filename": filename,
                                "page": page_number,
                                "content": document.page_content
                            }
                        )

                    context = "\n\n".join(context_parts)

                    # Initialize language model
                    llm = ChatOpenAI(
                        model="gpt-4o-mini",
                        temperature=0
                    )

                    # Improved prompt with conflict detection
                    prompt = f"""
                    You are a helpful document question-answering assistant.

                    Answer the user's question using ONLY the
                    information in the supplied PDF context.

                    IMPORTANT RULES:

                    1. Do not invent information.
                    2. If the answer is not available in the
                       documents, clearly say so.
                    3. Compare information from different documents.
                    4. If documents contain conflicting information,
                       clearly identify both claims.
                    5. Mention the filename and page number
                       associated with conflicting information.
                    6. Do not silently select one conflicting answer.
                    7. If the documents agree, provide a combined answer.
                    8. Use source labels such as [Source 1].
                    9. Keep the answer clear and easy to understand.

                    PDF CONTEXT:

                    {context}

                    USER QUESTION:

                    {question}

                    YOUR ANSWER:
                    """

                    response = llm.invoke(prompt)

                    answer = response.content

                # Save assistant response and retrieved passages
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "passages": passages
                    }
                )

        except Exception as e:

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": f"Error generating answer: {e}",
                    "sources": [],
                    "passages": []
                }
            )

    # Display complete chat history
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            # Display source references
            if message["role"] == "assistant" and message.get("sources"):

                st.markdown("### 📚 Sources")

                for filename, page_number, source_number in message["sources"]:

                    st.caption(
                        f"[Source {source_number}] "
                        f"📄 {filename} — Page {page_number}"
                    )

                # Display retrieved passages
                with st.expander("🔍 View Retrieved Document Passages"):

                    for passage in message["passages"]:

                        st.markdown(
                            f"**Retrieved Passage {passage['index']}**"
                        )

                        st.write(passage["content"])

                        st.caption(
                            f"File: {passage['filename']} | "
                            f"Page: {passage['page']}"
                        )

else:

    st.info(
        "Upload your PDF documents and click "
        "'Upload Your Files' before asking questions."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "📚 Multi-PDF RAG Assistant | "
    "Built with Streamlit, LangChain, OpenAI and FAISS."
)
