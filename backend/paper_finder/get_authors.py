from langchain_community.document_loaders import ArxivLoader
from langchain_core.documents import Document


def find_potential_advisors(keywords: str, max_results: int = 10) -> list[str]:
    # Load papers from arXiv
    loader = ArxivLoader(query=keywords, load_max_docs=max_results)
    papers: list[Document] = loader.load()

    author_set = []
    for doc in papers:
        metadata = doc.metadata
        print("metadata: ", metadata)
        authors = metadata.get("Authors", []).split(",")
        print("authors: ", authors)
        for author in authors:
            author_set.append(author)
        
        print("set:", author_set)
    return sorted(author_set)

