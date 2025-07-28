import os
from langchain_tavily import TavilySearch

from dotenv import load_dotenv
load_dotenv()


def find_author_websites(author_name: str) -> list[str]:
    """Gets author's personal and research websites."""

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
