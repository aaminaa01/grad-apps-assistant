import streamlit as st
import os
import getpass
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from backend.paper_finder.retreive_papers import get_papers
from backend.paper_finder.retreive_papers import get_keywords_from_input

st.set_page_config(page_title="Find Relevant Papers", layout="wide")
st.title("🔍 Find Research Papers & Advisors")

load_dotenv()
if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass(
        "Enter API key for Google Gemini: "
        )
st.session_state.GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

# Initialize chat model for extracting search terms for user input
model = init_chat_model("gemini-2.0-flash", model_provider="google_genai") 

# Initialize session state
if "keywords" not in st.session_state:
    st.session_state.keywords = []
if "papers" not in st.session_state:
    st.session_state.papers = []
if "query_submitted" not in st.session_state:
    st.session_state.query_submitted = False

# Step 1: Get user input
user_input = st.text_input("Enter your research interests or questions:")

# Step 2: Extract keywords when input is submitted
if st.button("💡 Extract Keywords"):
    if user_input.strip():
        with st.spinner("Extracting keywords..."):
            keywords = get_keywords_from_input(user_input, model)
            st.write(keywords)
            st.session_state.keywords = [kw.strip() for kw in keywords if 
                                         kw.strip()]
            st.session_state.query_submitted = False
            st.session_state.papers = []
    else:
        st.warning("Please enter something first.")

# Step 3: Show extracted keywords as search buttons
if st.session_state.keywords:
    st.markdown("### 🎯 Inferred Keywords")
    cols = st.columns(min(4, len(st.session_state.keywords)))  

    for i, keyword in enumerate(st.session_state.keywords):
        if cols[i % len(cols)].button(f"🔍 Search: {keyword}", key=f"kw_{i}"):
            with st.spinner(f"Searching for '{keyword}'..."):
                st.session_state.papers = get_papers(keyword)
                st.session_state.query_submitted = True

# Step 4: Show results
if st.session_state.query_submitted:
    if not st.session_state.papers:
        st.error("No papers found for this keyword.")
    else:
        st.markdown("### 📄 Results")
        for i, paper in enumerate(st.session_state.papers):
            with st.expander(f"{i+1}. {paper.metadata['Title']}"):
                st.markdown(f"**Authors**: {paper.metadata.get('Authors',
                                                               'N/A')}")
                st.markdown(f"**Published**: {paper.metadata.get('Published',
                                                                 'N/A')}")
                st.markdown(f"**Abstract**: {paper.metadata.get('Summary', 
                                                                'N/A')}")
                if st.button("🧠 Open QnA + Author Info", key=f"qna_{i}"):
                    st.session_state.selected_paper = paper
                    st.switch_page("pages/qna_page.py")
