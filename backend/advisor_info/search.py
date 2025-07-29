import os
from langchain_tavily import TavilySearch

from dotenv import load_dotenv
load_dotenv()


def find_author_websites(author_name: str) -> list[str]:
    """
    Search for an academic author's personal, university, or research websites 
    using Tavily.

    Args:
        author_name (str): The full name of the author to search for.

    Returns:
        list[str]: A list of up to 5 URLs pointing to relevant websites such 
                   as:
                   - university profile pages
                   - personal academic websites
                   - lab or research group homepages
    """

    query = (
        f"What are {author_name}'s research, university and personal websites?"
    )
    search_tool = TavilySearch(
        max_results=5,
        topic="general",
        tavily_api_key=os.environ.get("TAVILY_API_KEY"),
    )
    result = search_tool.invoke(query)
    return [r['url'] for r in result.get("results", [])]
