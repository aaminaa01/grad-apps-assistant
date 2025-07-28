import os
import getpass
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from rag_script import qna, get_qa_chain, chunk_all_pdfs_in_folder
from retreive_papers import get_papers, get_keywords_from_input

if __name__ == "__main__":

    load_dotenv()
    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")

    model = init_chat_model("gemini-2.0-flash", model_provider="google_genai")

    user_input = input("📨 What topic are you interested in? ")
    keywords = get_keywords_from_input(user_input, model)
    
    print(f"🔎 Inferred search terms: {keywords}")

    get_papers(keywords)
    paper_chunks = chunk_all_pdfs_in_folder()
    qna_chain = get_qa_chain(paper_chunks, model)
    qna(qna_chain)
