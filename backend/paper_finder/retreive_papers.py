import os
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.utilities.arxiv import ArxivAPIWrapper
import requests


def get_keywords_from_input(user_input: str, llm):
    '''Get search keywords from natural language input.'''
    prompt = ChatPromptTemplate.from_messages([
        ("system",
            "You are a research assistant that can identify research interests "
            "from general statements. Extract and infer relevant technical "
            "keywords and search terms from user input. "
            "Return just the search terms. "
            "If the input is already in an appropriate form, leave it as it is."
        ),
        ("human", "{input}")
    ])
    chain = prompt | llm | StrOutputParser()
    inferred_search_terms = chain.invoke({"input": user_input})
    if "," in inferred_search_terms:
        return inferred_search_terms.split(",")
    elif "\n" in inferred_search_terms:
        return inferred_search_terms.split("\n")
    else:
        return inferred_search_terms


def get_papers(query, save_dir="downloaded_papers"):
    '''Get papers from ArxivAPIWrapper and store locally'''
    arxiv = ArxivAPIWrapper(
        arxiv_search=None,
        arxiv_exceptions=None,
        top_k_results=3,
        ARXIV_MAX_QUERY_LENGTH=300,
        load_max_docs=3,
        load_all_available_meta=True,
        doc_content_chars_max=40000
    )
    docs = arxiv.load(query)

    os.makedirs(save_dir, exist_ok=True)

    for doc in docs:
        # print(doc)
        print(doc.metadata)
        # Save PDF locally

        pdf_path = Path(save_dir) / f"{doc.metadata['Title']}.pdf"

        for link in doc.metadata.get("links", []):
            if "/pdf/" in link:
                pdf_url = link
                break

        if not pdf_url:
            print(f"❌ No PDF URL found for {doc.metadata['Title']}")
            continue

        if not pdf_path.exists():
            try:            
                response = requests.get(pdf_url, timeout=10)
                response.raise_for_status()
                with open(pdf_path, "wb") as f:
                    f.write(response.content)
                print(f"✅ PDF saved to {pdf_path}")
            except Exception as e:
                print(f"❌ Failed to download PDF: {e}")
        else:
            print(f"⚠️ PDF already exists: {pdf_path}")

    return docs
