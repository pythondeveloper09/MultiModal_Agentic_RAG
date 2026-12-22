import os
import base64

import pymupdf 
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage  # Used to send image data to the multimodal LLM
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI  # Used to describe extracted images
from langchain_openai import ChatOpenAI  # Used to describe extracted images

# Global in-memory storage for vectorstore reference
VECTORSTORE_INSTANCE = None


def get_embeddings(provider: str, api_key: str):
    """Instantiate embeddings based on the chosen LLM provider."""
    if provider == "Google Gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            # model="models/embedding-001",   
            model = "gemini-embedding-001",
            google_api_key=api_key,
            client_args={"timeout": 20}  # Set HTTP timeout so embeddings fail fast instead of hanging
        )
    elif provider == "OpenAI":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model="text-embedding-3-large", 
            api_key=api_key,
            timeout=20,     # Fail fast if embedding request hangs
            max_retries=1   # Limit silent retries
        )
    else:
        raise ValueError("Unsupported provider selected.")


def process_and_index_pdfs(uploaded_files, provider: str, api_key: str) -> str:
    """
    Extracts text and image content from uploaded PDFs using PyMuPDF 
    and indexes them into Chroma DB.
    """
    global VECTORSTORE_INSTANCE
    text_docs = []      # Store text pages separately so only text gets chunked
    non_text_docs = []  # Store image descriptions and tables without chunking

    # Initialize the selected multimodal LLM to generate descriptions for images
    if provider == "Google Gemini":
        vision_llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", google_api_key=api_key, temperature=0.2, max_retries=1, timeout=20)  # Add timeout and retry limit to fail fast
    elif provider == "OpenAI":
        vision_llm = ChatOpenAI(model="gpt-4o", api_key=api_key, temperature=0.2, max_retries=1, timeout=20)  # Add timeout and retry limit to fail fast
    else:
        raise ValueError("Unsupported provider selected.")
    
    os.makedirs("./temp_uploads", exist_ok=True)
    
    for uploaded_file in uploaded_files:
        file_path = os.path.join("./temp_uploads", uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())   
        
        try:
            # 1. Extract Text
            print(f"Extracting text from {uploaded_file.name}...")  # Show text extraction progress
            loader = PyPDFLoader(file_path)
            pdf_docs = loader.load()
            for doc in pdf_docs:
                doc.metadata["source_file"] = uploaded_file.name
                # Convert 0-based page number from PyPDFLoader to 1-based to match tables and images
                if "page" in doc.metadata and isinstance(doc.metadata["page"], int):
                    doc.metadata["page"] += 1
                text_docs.append(doc)

            # 2. Extract Embedded Images / Tables using pymupdf
            images_processed = 0  # Limit LLM image descriptions to 5 per PDF
            with pymupdf.open(file_path) as doc_pdf:  # Automatically close PDF so temp file can be deleted
                for page_index in range(len(doc_pdf)):
                    page = doc_pdf[page_index]
                    image_list = page.get_images(full=True)
                    
                    for img_index, img in enumerate(image_list):    # 
                        if images_processed >= 5:  # Stop describing more images after reaching max 5 per PDF
                            break

                        xref = img[0]
                        base_image = doc_pdf.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]

                        # Skip tiny images like logos and icons (15 KB or smaller)
                        if len(image_bytes) <= 15000:
                            continue

                        # Skip unsupported image formats before sending to the LLM
                        if image_ext.lower() not in ["png", "jpg", "jpeg", "webp"]:
                            continue

                        images_processed += 1
                        print(f"Describing image {images_processed} on page {page_index + 1} of {uploaded_file.name}...")  # Show image progress
                        
                        # Convert image to base64 for vision processing
                        base64_image = base64.b64encode(image_bytes).decode('utf-8')
                        mime_type = "image/jpeg" if image_ext == "jpg" else f"image/{image_ext}"

                        # Generate a searchable text description of the image using the LLM
                        try:
                            img_message = HumanMessage(
                                content=[
                                    {"type": "text", "text": "Provide a short, clear description of this image, chart, or diagram, including key numbers, labels, and takeaways."},
                                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}}
                                ]
                            )
                            img_response = vision_llm.invoke([img_message])
                            if isinstance(img_response.content, list):
                                # Extract text if Gemini returns a list of content blocks
                                parts = []
                                for block in img_response.content:
                                    if isinstance(block, dict) and "text" in block and block.get("type", "text") == "text":
                                        parts.append(block["text"])
                                    elif isinstance(block, str):
                                        parts.append(block)
                                image_description = "\n".join(parts).strip()
                            else:
                                image_description = str(img_response.content).strip()
                        except Exception as e:
                            # Print the error in terminal so failures are visible
                            print(f"Image description failed on page {page_index + 1}: {e}")
                            image_description = f"Image on page {page_index + 1} of {uploaded_file.name}."

                        if not image_description:
                            image_description = f"Image on page {page_index + 1} of {uploaded_file.name}."

                        # Add image document entry with searchable text description
                        image_doc = Document(
                            page_content=image_description,
                            metadata={
                                "source_file": uploaded_file.name,
                                "page": page_index + 1,
                                "type": "image"
                            }
                        )
                        non_text_docs.append(image_doc)

                    # 3. Extract Tables using pymupdf's built-in table finder
                    print(f"Extracting tables from page {page_index + 1} of {uploaded_file.name}...")  # Show table extraction progress
                    tables = page.find_tables()
                    for table in tables:
                        rows = table.extract()
                        if not rows:
                            continue
                        # Format each row as a simple markdown table line
                        table_lines = []
                        for row in rows:
                            clean_cells = [str(cell).replace("\n", " ").strip() if cell is not None else "" for cell in row]
                            table_lines.append("| " + " | ".join(clean_cells) + " |")
                        if len(table_lines) > 1:
                            table_lines.insert(1, "| " + " | ".join(["---"] * len(rows[0])) + " |")
                        table_text = "\n".join(table_lines)

                        if table_text.replace("|", "").replace("-", "").strip():
                            table_doc = Document(
                                page_content=table_text,
                                metadata={
                                    "source_file": uploaded_file.name,
                                    "page": page_index + 1,
                                    "type": "table"
                                }
                            )
                            non_text_docs.append(table_doc)
        finally:
            # Delete temporary PDF file after processing
            if os.path.exists(file_path):
                os.remove(file_path)

    # Chunk ONLY text documents, keeping image descriptions and tables intact
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    split_text_docs = text_splitter.split_documents(text_docs)
    all_docs = split_text_docs + non_text_docs

    if not all_docs:
        raise ValueError("No text, tables, or images could be extracted from the uploaded PDF(s).")

    # Reset previous Chroma collection so old and new PDFs do not get mixed
    if VECTORSTORE_INSTANCE is not None:
        try:
            VECTORSTORE_INSTANCE.delete_collection()
        except Exception:
            pass
        VECTORSTORE_INSTANCE = None

    # Index into ChromaDB
    print(f"Indexing {len(all_docs)} documents into ChromaDB...")  # Show Chroma indexing progress
    embeddings = get_embeddings(provider, api_key)
    VECTORSTORE_INSTANCE = Chroma.from_documents(  
        documents=all_docs,
        embedding=embeddings,
        collection_name="multimodal_rag_collection"
    )
    print("ChromaDB indexing complete!")  # Confirm ChromaDB indexing finished
    
    return f"Successfully processed and indexed {len(uploaded_files)} PDF(s)!"


@tool
def pdf_retrieval_tool(query: str) -> str:
    """
    Search and retrieve relevant text chunks, table data, and image content 
    from uploaded PDFs based on the user query.
    """
    global VECTORSTORE_INSTANCE
    if VECTORSTORE_INSTANCE is None:
        return "No documents indexed yet. Please upload PDFs first."

    retriever = VECTORSTORE_INSTANCE.as_retriever(search_kwargs={"k": 4})
    results = retriever.invoke(query)  
    
    formatted_results = []
    for i, doc in enumerate(results):
        source = doc.metadata.get("source_file", "Unknown")
        page = doc.metadata.get("page", "N/A")
        doc_type = doc.metadata.get("type", "text")
        
        if doc_type == "image":
            # Return the image description with source and page instead of raw base64
            formatted_results.append(
                f"[Result {i+1} - IMAGE] (Source: {source}, Page: {page})\n{doc.page_content}"
            )
        elif doc_type == "table":
            # Return the table text/markdown with source and page
            formatted_results.append(
                f"[Result {i+1} - TABLE] (Source: {source}, Page: {page})\n{doc.page_content}"
            )
        else:
            formatted_results.append(
                f"[Result {i+1} - TEXT] (Source: {source}, Page: {page})\n{doc.page_content}"
            )

    return "\n\n---\n\n".join(formatted_results)