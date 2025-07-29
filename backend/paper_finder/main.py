"""
main.py

This script orchestrates the full pipeline for research paper discovery and 
interactive Q&A using LangChain and Gemini LLM.

Steps:
1. Load the user's Google Gemini API key from the environment or prompt for it 
   securely.
2. Initialize the Gemini chat model.
3. Ask the user for their research interest in natural language.
4. Use an LLM to infer technical search keywords from the user's input.
5. Search for and download relevant papers from ArXiv based on the inferred 
   keywords.
6. Chunk all downloaded PDFs into smaller documents for retrieval.
7. Initialize a RetrievalQA chain using the chunked documents and the Gemini 
   model.
8. Enter a Q&A loop where the user can ask questions about the papers.

Dependencies:
- LangChain
- dotenv
- requests
- ArXiv API
- Google Generative AI (via LangChain)
"""
import os
import getpass
import yaml
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from rag_script import qna, get_qa_chain, chunk_all_pdfs_in_folder
from retreive_papers import get_papers, get_keywords_from_input

if __name__ == "__main__":

    load_dotenv()
    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = getpass.getpass(
            "Enter API key for Google Gemini: "
            )

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    chat_model = config["chat"]["model"]
    chat_model_provider = config["chat"]["provider"]

    model = init_chat_model(chat_model, model_provider=chat_model_provider)

    user_input = input("📨 What topic are you interested in? ")
    keywords = get_keywords_from_input(user_input, model)
    
    print(f"🔎 Inferred search terms: {keywords}")

    if isinstance(keywords, list):
        query = " ".join(keywords)
    else:
        query = keywords
    get_papers(query)
    paper_chunks = chunk_all_pdfs_in_folder()
    qna_chain = get_qa_chain(paper_chunks, model)
    qna(qna_chain)
