import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from tools import process_and_index_pdfs
from agents import create_multimodal_rag_graph

# 1. Page Configuration
st.set_page_config(page_title="Multimodal Agentic RAG", page_icon="🤖", layout="wide")
st.title("📄 MultiModal Agentic RAG Assistant")

# 2. Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed" not in st.session_state:
    st.session_state.indexed = False

# Track filenames of currently indexed PDFs
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

# 3. Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Provider & API Key Selection
    provider = st.selectbox("Choose API Provider", ["Google Gemini", "OpenAI"])
    api_key = st.text_input(f"Enter {provider} API Key", type="password")
    
    st.divider()
    
    # Start New Chat Button
    if st.button("➕ Start New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # File Upload Section
    st.header("📁 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs (containing text, images, tables)", 
        type=["pdf"], 
        accept_multiple_files=True
    )

    if st.button("Process & Index PDFs"):
        if not api_key:
            st.error(f"Please provide an API Key for {provider} first.")
        elif not uploaded_files:
            st.warning("Please upload at least one PDF file.")
        else:
            with st.spinner("Extracting text, images, and tables..."):
                try:
                    status_msg = process_and_index_pdfs(uploaded_files, provider, api_key)
                    st.session_state.indexed = True
                    # Save names of indexed PDFs in session state
                    st.session_state.indexed_files = [f.name for f in uploaded_files]
                    st.success(status_msg)
                except Exception as e:
                    st.error(f"Failed to process documents: {e}")

    # Display currently indexed PDF filenames in the sidebar
    if st.session_state.indexed_files:
        st.write("**Currently Loaded PDFs:**")
        for file_name in st.session_state.indexed_files:
            st.write(f"- {file_name}")

# 4. Render Conversation History
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):   # display human msg icon 
            st.markdown(msg.content)    # display human question - user prompt
    elif isinstance(msg, AIMessage): 
        with st.chat_message("assistant"):  # display AI assistant icon
            st.markdown(msg.content)        # display AI assistant response 

# 5. User Input and Execution
user_query = st.chat_input("Ask anything about your uploaded PDFs...")

if user_query:
    if not api_key:
        st.error("Please enter your API key in the sidebar.")
        st.stop()

    if not st.session_state.indexed:
        st.warning("Please upload and index PDF documents before asking questions.")
        st.stop()

    # Display user input
    st.session_state.messages.append(HumanMessage(content=user_query))
    with st.chat_message("user"):   # display human msg icon - for current prompt
        st.markdown(user_query)     # display human msg prompt - for current prompt

    # Initialize Agent & Stream Output
    with st.chat_message("assistant"):  # display AI msg icon - for current prompt response
        with st.spinner("Agent thinking & retrieving content..."):
            try:
                graph = create_multimodal_rag_graph(provider, api_key)
                
                # Execute LangGraph pipeline passing prior conversation state
                response = graph.invoke({"messages": st.session_state.messages})
                
                # Extract final message safely for both str and list (Gemini) formats
                raw_content = response["messages"][-1].content
                if isinstance(raw_content, list):
                    text_parts = []
                    for block in raw_content:
                        if isinstance(block, dict) and "text" in block and block.get("type", "text") == "text":
                            text_parts.append(block["text"])
                        elif isinstance(block, str):
                            text_parts.append(block)
                    final_response = "\n".join(text_parts)
                else:
                    final_response = raw_content
                # Fallback in case the model returns only non-text blocks
                if not final_response:
                    final_response = "I could not generate a response. Please try again."
                st.markdown(final_response)    # display AI msg response - for current prompt response
                
                # Save assistant response to session state
                st.session_state.messages.append(AIMessage(content=final_response))

            except Exception as e:
                st.error(f"An error occurred while processing your request: {e}")