from backend.advisor_info.search import find_author_websites
from backend.advisor_info.scrape import extract_website_content
from backend.advisor_info.extract import analyze_author_info


def advisor_lookup(author_name):
    """
    Perform a full lookup to determine if an academic author is a suitable 
    graduate advisor.

    This function performs the following steps:
        1. Uses a web search tool to find URLs related to the author's 
           professional presence.
        2. Fetches and extracts visible content from those websites.
        3. Uses an LLM to analyze the content and extract:
            - Contact email(s)
            - Research interests
            - Whether the author is accepting PhD or MS students
            - Any application criteria or guidance

    Args:
        author_name (str): Full name of the academic or researcher.

    Returns:
        List[Tuple[str, str]]: A list of (URL, extracted_info) tuples where 
                               `extracted_info` is the LLM's structured 
                               summary of the advisor's information.

    """

    urls = find_author_websites(author_name)
    docs = extract_website_content(urls)
    info = analyze_author_info(docs)
    return info


if __name__ == "__main__":
    author = input("Enter author name: ")
    result = advisor_lookup(author)
    print(result)
