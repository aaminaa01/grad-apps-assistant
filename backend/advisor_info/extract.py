import os
import getpass
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass(
        "Enter API key for Google Gemini: "
    )


model = init_chat_model("gemini-2.0-flash", model_provider="google_genai")


def analyze_author_info(docs) -> list:
    """Get contact info and research interests of the provided author."""

    prompt = ChatPromptTemplate.from_template(
        """
        Given the following academic webpage content:

        "{page_content}"

        Extract the following:
        1. Contact email(s)
        2. Research interests
        3. Whether they are accepting graduate students (PhD or MS)
        4. Any eligibility criteria or instructions for prospective students.

        Return answers clearly labeled, do not make any requests or ask questions.
        If there was no content provided to you, simply say 'Unable to extract information'.
        """
    )
    outputs = []
    for url, content in docs:
        try:
            chain = prompt | model
            response = chain.invoke({"page_content": content})
            outputs.append((url, response.content))
            print(response.content)
        except RuntimeError as e:
            print(f"Runtime error with LLM on {url}: {e}")
        except ValueError as e:
            print(f"Value error with LLM on {url}: {e}")
    return outputs
