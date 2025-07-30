import getpass
import logging
import os
import yaml
from typing import List
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.language_models.chat_models import BaseChatModel
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from collections import defaultdict
from pathlib import Path
import webbrowser

with open("configs/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

EMBEDDING_MODEL = config["embedding"]["model"]
EMBEDDING_TASK_TYPE = config["embedding"]["task_type"]
EMBEDDING_PERSIST_DIRECTORY = config["embedding"]["persist_directory"]
CHUNK_SIZE = config["chunking"]["chunk_size"]
CHUNK_OVERLAP = config["chunking"]["chunk_overlap"]

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)


def chunk_pdf(pdf_path: str) -> List:
    """
    Load and split a single PDF into smaller chunks recursively using
    RecursiveCharacterTextSplitter.

    Args:
        pdf_path (str): Path to the PDF file.

    Returns:
        List: A list of chunked Document objects with metadata including page 
        number and source.
    """
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunked_docs = []
    for doc in docs:
        chunks = text_splitter.split_documents([doc])
        for chunk in chunks:
            chunk.metadata['page'] = doc.metadata['page']
            chunk.metadata['source'] = doc.metadata['source']
            chunked_docs.append(chunk)
    return chunked_docs


def chunk_all_pdfs_in_folder(folder_path: str = "downloaded_papers") -> List:
    """
    Process and chunk all PDF files in the specified folder.

    Args:
        folder_path (str, optional): Path to the folder containing PDF files.
                                     Defaults to "downloaded_papers".

    Returns:
        List: A combined list of chunks from all PDFs in the folder.
    """
    all_chunks = []
    folder = Path(folder_path)
    for pdf_file in folder.glob("*.pdf"):
        try:
            logger.info("Processing %s", pdf_file.name)
            chunks = chunk_pdf(str(pdf_file))
            all_chunks.extend(chunks)
            logger.info("Chunked %i chunks from %s", len(chunks), pdf_file.name)
        except Exception as e:
            logger.error("Error processing %s: %s", pdf_file.name, e)
    logger.info("\nTotal chunks: %i", len(all_chunks))
    return all_chunks


def get_qa_chain(chunked_papers: List, model: BaseChatModel) -> RetrievalQA:
    """
    Set up a RetrievalQA chain to allow question-answering over chunked 
    documents.

    Args:
        chunked_papers (List): A list of chunked documents (from paper PDFs).
        model: A LangChain-compatible language model instance.


    Returns:
        RetrievalQA: A LangChain RetrievalQA chain for querying the documents.
    """
    load_dotenv()
    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = getpass.getpass(
            "Enter API key for Google Gemini: "
            )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        task_type=EMBEDDING_TASK_TYPE
    )

    db = Chroma.from_documents(
        documents=chunked_papers,
        embedding=embeddings,
        persist_directory=EMBEDDING_PERSIST_DIRECTORY
    )

    retriever = db.as_retriever()

    qa_chain = RetrievalQA.from_chain_type(
        llm=model,
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain


def qna(qa_chain: RetrievalQA) -> None:
    """
    Interactively ask questions about the papers via a RetrievalQA chain. The 
    question-answer process will continue indefinitely unless the user 
    explicitly exits.

    Args:
        qa_chain (RetrievalQA): The QA chain set up with embedded documents 
        and the LLM to use for for retrieval augmented generation.

    Returns:
        None
    """
    while True:
        question = input(
            "What would you like to know about the paper? Type 'exit' to exit."
            )
        if question.lower() == "exit":
            break

        result = qa_chain.invoke({"query": question})

        answer = result['result']
        source_docs = result['source_documents']

        # Group page numbers by PDF source
        file_pages = defaultdict(set)
        for doc in source_docs:
            metadata = doc.metadata
            source = metadata['source'].replace("\\", "/")
            page = metadata.get('page', 0)
            file_pages[source].add(page + 1)  # page is 0-indexed

        for i, (source, pages) in enumerate(file_pages.items()):
            pages_sorted = sorted(pages)
            first_page = pages_sorted[0]
            page_url = f"http://localhost:8050/{source}#page={first_page}"
            logger.info("Opening source page: %s", page_url)
            webbrowser.open_new_tab(page_url)

