from langchain_community.document_loaders import ScrapingAntLoader
import os

from dotenv import load_dotenv
load_dotenv()


def extract_website_content(urls: list[str]) -> list[str]:
    """Extract content of all websites relevant to the author."""

    all_docs = []
    for url in urls:
        try:
            loader = ScrapingAntLoader(
                [url],
                api_key=os.environ.get("SCRAPINGANT_API_KEY"),
                continue_on_failure=True
            )

            docs = loader.load()
            if docs:
                all_docs.append((url, docs[0].page_content))
        except (ValueError, RuntimeError, ImportError) as e:
            print(f"Failed to load {url}: {e}")
        except Exception as e:
            # Log unexpected exceptions separately
            print(f"Unexpected error loading {url}: {e}")
    return all_docs
