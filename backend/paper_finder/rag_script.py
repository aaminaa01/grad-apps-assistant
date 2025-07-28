import getpass
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import GooglePalmEmbeddings

from collections import defaultdict
from pathlib import Path
import webbrowser


def chunk_pdf(pdf_path):
    '''Chunk the given PDF using RecursiveCharacterTextSplitter'''
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, 
                                                   chunk_overlap=100)
    chunked_docs = []
    for doc in docs:
        chunks = text_splitter.split_documents([doc])
        for chunk in chunks:
            chunk.metadata['page'] = doc.metadata['page']
            chunk.metadata['source'] = doc.metadata['source']
            chunked_docs.append(chunk)
    return chunked_docs
  

def chunk_all_pdfs_in_folder(folder_path="downloaded_papers"):
    '''Chunk all PDFs in the downloaded papers folder'''
    all_chunks = []
    folder = Path(folder_path)
    for pdf_file in folder.glob("*.pdf"):
        try:
            print(f"📄 Processing {pdf_file.name}")
            chunks = chunk_pdf(pdf_file)
            all_chunks.extend(chunks)
            print(f"✅ Chunked {len(chunks)} chunks from {pdf_file.name}")
        except Exception as e:
            print(f"❌ Error processing {pdf_file.name}: {e}")
    print(f"\n🧩 Total chunks: {len(all_chunks)}")
    return all_chunks


def get_qa_chain(chunked_papers, model):
    '''Create chain for asking questions from the embedded, chunked papers'''
    # embeddings = HuggingFaceEmbeddings(
    #     model_name="sentence-transformers/all-MiniLM-L6-v2"
    #     )


    load_dotenv()
    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = getpass.getpass(
            "Enter API key for Google Gemini: "
            )
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-exp-03-07",
        task_type="retrieval_document"
        )


    db = Chroma.from_documents(
        documents=chunked_papers,
        embedding=embeddings,
        persist_directory="./chroma_db"  
    )

    retriever = db.as_retriever()

    qa_chain = RetrievalQA.from_chain_type(
        llm=model,
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain


def qna(qa_chain):
    '''Ask questions about the paper'''
    while True:
        question = input("What would you like to know about the paper? Type 'exit' to exit. ")
        if question.lower() == "exit":
            break

        result = qa_chain.invoke({"query": question})

        answer = result['result']
        source_docs = result['source_documents']

        print("\n💬 Answer:")
        print(answer)

        # Group page numbers by PDF source
        file_pages = defaultdict(set)
        for doc in source_docs:
            metadata = doc.metadata
            source = metadata['source'].replace("\\", "/")
            page = metadata.get('page', 0)
            file_pages[source].add(page + 1)  # page is 0-indexed

        print("\n📚 Source Metadata:")
        for i, (source, pages) in enumerate(file_pages.items()):
            pages_sorted = sorted(pages)
            print(f"Result #{i+1}: File: {source}")
            print(f"🔢 Pages Mentioned: {pages_sorted}")
            first_page = pages_sorted[0]
            page_url = f"http://localhost:8050/{source}#page={first_page}"
            print(f"🔗 Opening source page: {page_url}")
            webbrowser.open_new_tab(page_url)



