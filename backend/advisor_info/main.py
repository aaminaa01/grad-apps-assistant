from search import find_author_websites
from scrape import extract_website_content
from extract import analyze_author_info


def advisor_lookup(author_name):
    urls = find_author_websites(author_name)
    docs = extract_website_content(urls)
    info = analyze_author_info(author_name, docs)
    return info


if __name__ == "__main__":
    author = input("Enter author name: ")
    result = advisor_lookup(author)
    print(result)
