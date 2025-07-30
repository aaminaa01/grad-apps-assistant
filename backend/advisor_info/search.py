import os
import yaml
from langchain_tavily import TavilySearch

from dotenv import load_dotenv
load_dotenv()

with open("configs/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

MAX_SEARCH_RESULTS = config["tavily_search"]["max_search_results"]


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
        max_results=MAX_SEARCH_RESULTS,
        topic="general",
        tavily_api_key=os.environ.get("TAVILY_API_KEY"),
    )
    result = search_tool.invoke(query)
    return [r['url'] for r in result.get("results", [])]
