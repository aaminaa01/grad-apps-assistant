import yaml
import logging
import os
from pathlib import Path
from typing import List, Union

import requests
from langchain_community.utilities.arxiv import ArxivAPIWrapper
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

with open("configs/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

MAX_SEARCH_RESULTS = config["arxiv_search"]["top_k_results"]
MAX_QUERY_LENGTH = config["arxiv_search"]["max_query_length"]
MAX_DOCS = config["arxiv_search"]["max_docs"]
LOAD_ALL_AVAILABLE_META = config["arxiv_search"]["load_all_available_meta"]
MAX_CONTENT_CHARS = config["arxiv_search"]["max_content_chars"]

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def get_keywords_from_input(user_input: str, llm: BaseChatModel) -> Union[List[str], str]:
    """
    Use an LLM to convert general or descriptive input into a 
    list of concise research-related keywords. If the input already consists 
    of appropriate keywords, it is returned unchanged.

    Args:
        user_input (str): A natural language description of research interests 
                          or topics.
        llm: A LangChain-compatible language model instance.

    Returns:
        Union[List[str], str]: A list of inferred search keywords if multiple 
                               are found, or the string as-is if no splitting 
                               pattern (comma/newline) is detected.
    
    Example:
        >>> get_keywords_from_input("I'm interested in explainable AI and graph neural networks", llm)
        ['explainable AI', 'graph neural networks']
    """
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
        return [term.strip() for term in inferred_search_terms.split(",")]
    elif "\n" in inferred_search_terms:
        return [term.strip() for term in inferred_search_terms.split("\n")]
    else:
        return inferred_search_terms


def get_papers(query: str, save_dir: str = "downloaded_papers") -> List:
    """
    Search ArXiv for papers matching the given query and download the 
    associated PDFs locally.

    Args:
        query (Union[str, List[str]]): Search string or list of keywords to 
                                       query ArXiv with.
        save_dir (str, optional): Directory where downloaded PDFs will be 
                                  saved. Defaults to "downloaded_papers".

    Returns:
        List: A list of LangChain Document objects containing metadata and 
              content for each retrieved paper.

    Notes:
        - Uses `ArxivAPIWrapper` with a maximum of 3 papers per query.
        - If a paper's PDF already exists in the save directory, it is not 
          downloaded again.
        - Only PDFs with valid `/pdf/` links are downloaded.
    
    """
    arxiv = ArxivAPIWrapper(
        arxiv_search=None,
        arxiv_exceptions=None,
        top_k_results=MAX_SEARCH_RESULTS,
        ARXIV_MAX_QUERY_LENGTH=MAX_QUERY_LENGTH,
        load_max_docs=MAX_DOCS,
        load_all_available_meta=LOAD_ALL_AVAILABLE_META,
        doc_content_chars_max=MAX_CONTENT_CHARS
    )
    docs = arxiv.load(query)

    os.makedirs(save_dir, exist_ok=True)

    for doc in docs:
        pdf_path = Path(save_dir) / f"{doc.metadata['Title']}.pdf"

        pdf_url = None
        for link in doc.metadata.get("links", []):
            if "/pdf/" in link:
                pdf_url = link
                break

        if not pdf_url:
            logger.info("No PDF URL found for %s", doc.metadata['Title'])
            continue

        if not pdf_path.exists():
            try:            
                response = requests.get(pdf_url, timeout=10)
                response.raise_for_status()
                with open(pdf_path, "wb") as f:
                    f.write(response.content)
                logger.info(f"PDF saved to {pdf_path}")
            except Exception as e:
                logger.error("Failed to download PDF: %s", e)
        else:
            logger.info(f"PDF already exists: {pdf_path}")

    return docs
