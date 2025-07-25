import getpass
import os
from pathlib import Path
import arxiv
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import ArxivLoader
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from literalai import LiteralClient

from dotenv import load_dotenv
import requests

load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")

model = init_chat_model("gemini-2.0-flash", model_provider="google_genai")


def get_keywords_from_input(user_input: str, llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            (
                "You are a research assistant that can identify research interests "
                "from general statements. Extract and infer relevant technical "
                "keywords and search terms from user input. "
                "Return just the search terms. "
                "If the input is already in an appropriate form, leave it as it is."
            )
        )),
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


def get_papers_from_keywords(search_term, max_results=5, save_dir="downloaded_papers"):
    """
        This function searches for recent papers on the search term using
        the ArXIV API. It returns and prints the paper titles, authors, 
        affiliations and summaries. It also retrieves the PDFs of the 
        papers and puts them in a database so they can be used in a RAG 
        based QnA session on the paper.
    """
    if isinstance(search_term, str):
        search_terms = [search_term]
    else:
        search_terms = search_term

    os.makedirs(save_dir, exist_ok=True)
    all_papers = []

    for term in search_terms:
        print(f"\n🔍 Searching for papers with keyword: '{term.strip()}'")
        
        search = arxiv.Search(
            query=term.strip(),
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate, # add citations to criteria as well (sum of weighted?)
            sort_order=arxiv.SortOrder.Descending,
        )

        for result in search.results():
            paper_data = {
                "title": result.title,
                "authors": [author.name for author in result.authors],
                "summary": result.summary,
                "pdf_url": result.pdf_url,
                "published": result.published,
                "primary_category": result.primary_category,
                "arxiv_id": result.get_short_id()
            }

            print(f"\n📄 Title: {paper_data['title']}")
            print(f"👥 Authors: {', '.join(paper_data['authors'])}")
            print(f"📅 Published: {paper_data['published'].date()}")
            print(f"📚 Category: {paper_data['primary_category']}")
            print(f"📝 Summary: {paper_data['summary'][:500]}...")
            print(f"🔗 PDF URL: {paper_data['pdf_url']}")

            # Save PDF locally
            pdf_path = Path(save_dir) / f"{paper_data['arxiv_id']}.pdf"
            if not pdf_path.exists():
                try:
                    response = requests.get(paper_data['pdf_url'], timeout=10)
                    response.raise_for_status()
                    with open(pdf_path, "wb") as f:
                        f.write(response.content)
                    print(f"✅ PDF saved to {pdf_path}")
                except Exception as e:
                    print(f"❌ Failed to download PDF: {e}")
            else:
                print(f"⚠️ PDF already exists: {pdf_path}")

            all_papers.append(paper_data)

    return all_papers
    

def retrieve_from_arxiv_loader(arxiv_query):
    arxiv_docs = ArxivLoader(query=arxiv_query, load_max_docs=1).load()
    # Prepare arXiv results for display
    arxiv_papers = [
        f"Published: {doc.metadata['Published']} \n Title: {doc.metadata['Title']} \n Authors: {doc.metadata['Authors']} \n Summary: {doc.metadata['Summary'][:50]}... \n---\n"
        for doc in arxiv_docs]
    print(arxiv_papers)

    # DB PORTION
    pdf_data = []
    for doc in arxiv_docs:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = text_splitter.create_documents([doc.page_content])
        pdf_data.append(texts)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-l6-v2")
    db = Chroma.from_documents(pdf_data[0], embeddings)

    # CHAIN PORTION
    llm = ChatGoogleGenerativeAI(model='gemini-2.0-flash',
                         temperature=0)
    
    client = LiteralClient()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Use provided {context} to answer {question}. Do not use prior knowledge. ",
            ),
            ("human", "{question}"),
        ]
    )

    prompt.input_variables = ["context", "question"]

    chain = RetrievalQA.from_chain_type(llm=llm,
                                        chain_type="stuff",
                                        retriever=db.as_retriever(),
                                        chain_type_kwargs={
                                            "verbose": True,
                                            "prompt": prompt
                                        }
                                        )
    
    return chain
    

def ask_question(chain, question: str):
    response = chain.run(question)
    print(f"\n🤖 Answer: {response}")
    return response


# query = (
#     "I enjoyed studying formal methods and discrete math. "
#     "I also am interested in government and the social sector. "
#     "I also am interested in network science."
# )


# search_terms = get_keywords_from_input(query, model)
# print(search_terms)

# retrieve_from_arxiv_loader("social network science")

# chain = retrieve_from_arxiv_loader("graph neural networks")
# ask_question(chain, "What are some applications of GNNs in social networks?")

if __name__ == "__main__":
    user_input = input("📨 What topic are you interested in? ")
    keywords = get_keywords_from_input(user_input, model)
    
    print(f"🔎 Inferred search terms: {keywords}")
    
    # get_papers_from_keywords(keywords, max_results=2)
    
    arxiv_query = keywords[0]  # Simplified; you could support multiple
    chain = retrieve_from_arxiv_loader(arxiv_query)
    
    while True:
        question = input("\n❓ Ask a question about the paper (or type 'exit'): ")
        if question.lower() == "exit":
            break
        ask_question(chain, question)
