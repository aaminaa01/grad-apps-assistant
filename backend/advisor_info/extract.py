import os
import getpass
import yaml
import logging
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from configs.prompts import get_author_info_prompt
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass(
        "Enter API key for Google Gemini: "
    )

with open("configs/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

chat_model = config["chat"]["model"]
chat_model_provider = config["chat"]["provider"]

model = init_chat_model(chat_model, model_provider=chat_model_provider)


def analyze_author_info(docs) -> list:
    """
    Analyze scraped academic web pages to extract contact details and academic 
    intent.

    This function takes a list of (URL, text_content) tuples and uses an LLM 
    to extract:
      1. Contact email(s)
      2. Research interests
      3. Whether the author is currently accepting graduate students (PhD or 
      MS)
      4. Any eligibility criteria or instructions for prospective students

    Args:
        docs (List[Tuple[str, str]]): A list of tuples containing the URL of 
        the webpage 
                                      and its visible text content.

    Returns:
        List[Tuple[str, str]]: A list of tuples where each entry contains:
            - the URL of the source page (str)
            - the LLM-extracted response (str)
    """

    prompt = get_author_info_prompt()

    outputs = []
    for url, content in docs:
        try:
            chain = prompt | model
            response = chain.invoke({"page_content": content})
            outputs.append((url, response.content))
            logger.info(response.content)
        except RuntimeError as e:
            logger.error("Runtime error with LLM on %s: %s", url, e)
        except ValueError as e:
            logger.error("Value error with LLM on %s: %s", url, e)
    return outputs
