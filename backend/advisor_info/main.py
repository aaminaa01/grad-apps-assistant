from backend.advisor_info.search import find_author_websites
from backend.advisor_info.scrape import extract_website_content
from backend.advisor_info.extract import analyze_author_info


def advisor_lookup(author_name):
    """Lookup whether an author is suitable as a graduate advisor."""
    urls = find_author_websites(author_name)
    docs = extract_website_content(urls)
    info = analyze_author_info(docs)
    return info


if __name__ == "__main__":
    author = input("Enter author name: ")
    result = advisor_lookup(author)
    print(result)
