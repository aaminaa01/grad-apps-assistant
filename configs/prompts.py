from langchain_core.prompts import ChatPromptTemplate


def get_author_info_prompt():
    """
    Returns a structured prompt for extracting key academic details from a 
    professor's website content.

    The prompt asks the LLM to extract:
      1. Contact email(s)
      2. Research interests
      3. Whether the author is accepting graduate students (PhD or MS)
      4. Any eligibility criteria or instructions for prospective students

    The output should be clearly labeled and avoid speculation or 
    conversational tone.
    """
    return ChatPromptTemplate.from_template(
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
