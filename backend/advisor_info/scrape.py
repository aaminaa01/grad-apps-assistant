import requests
from bs4 import BeautifulSoup
import time
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def extract_website_content(urls: list[str]) -> list[tuple[str, str]]:
    """
    Fetch and extract readable text content from a list of web pages.

    This function makes HTTP requests to the provided URLs, parses the HTML 
    using BeautifulSoup, and extracts visible text while removing non-
    informative elements such as scripts, styles, headers, footers, and 
    navigation menus.

    Args:
        urls (list[str]): A list of website URLs to fetch and parse.

    Returns:
        list[tuple[str, str]]: A list of tuples where each tuple contains:
            - the original URL (str)
            - the cleaned visible text content from the page (str)
    """

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    all_docs = []

    for url in urls:
        try:
            logger.info("Fetching: %s", url)
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            # Remove unwanted tags
            for script in soup(["script", "style", "header", "footer", "nav", "aside"]):
                script.extract()

            # Get visible text
            text = soup.get_text(separator="\n")
            lines = [line.strip() for line in text.splitlines()]
            visible_text = "\n".join(line for line in lines if line)

            all_docs.append((url, visible_text))

            time.sleep(1)  # be polite and avoid hammering sites
        except requests.RequestException as e:
            logger.error("Failed to load %s: %s", url, e)
        except Exception as e:
            logger.error("Unexpected error with %s: %s", url, e)

    return all_docs
