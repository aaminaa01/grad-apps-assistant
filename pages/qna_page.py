import streamlit as st
import os
import getpass
import yaml
from dotenv import load_dotenv
from urllib.parse import quote
from backend.paper_finder.rag_script import chunk_pdf, get_qa_chain
from backend.advisor_info.main import advisor_lookup
from langchain.chat_models import init_chat_model
import asyncio

# Ensure asyncio event loop is set in Streamlit's thread
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

load_dotenv()
if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")

with open("configs/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

chat_model = config["chat"]["model"]
chat_model_provider = config["chat"]["provider"]
        
# Set page layout
st.set_page_config(page_title="QnA + Advisor Info", layout="wide")
st.title("🧠 Paper QnA & 🧑‍🏫 Advisor Lookup")

# Load selected paper from session state
paper = st.session_state.get("selected_paper", None)

if not paper:
    st.warning("No paper selected. Please go back and choose one.")
    st.stop()

pdf_path = f"downloaded_papers/{paper.metadata['Title']}.pdf"

# Chunk the PDF
with st.spinner("🔍 Chunking paper..."):
    chunks = chunk_pdf(pdf_path)

# Load model for RAG QnA
model = init_chat_model(chat_model, model_provider=chat_model_provider)

# Build QnA chain
with st.spinner("⚙️ Setting up QnA chain... (this may take a few moments)"):
    qa_chain = get_qa_chain(chunks, model)

# Ask user to enter a question
question = st.text_input("Ask a question about the paper:")
ask_button = st.button("🔍 Ask Question")

if ask_button and question:
    with st.spinner("💬 Generating answer..."):
        result = qa_chain.invoke({"query": question})
        answer = result['result']
        source_docs = result['source_documents']

        st.markdown("### 💬 Answer")
        st.write(answer)

        st.markdown("### 📚 Source Pages:")
        answer_pages = []
        for doc in source_docs:
            metadata = doc.metadata
            page = metadata.get('page', 0) + 1
            if page not in answer_pages:
                answer_pages.append(page)
        st.markdown(f"Answer retrieved from page(s): {answer_pages}")
        first_page_in_answer = source_docs[0].metadata.get('page', 0) + 1
        source = source_docs[0].metadata.get("source", pdf_path)
        encoded_source = quote(source)
        page_url = (
            f"http://localhost:8050/{encoded_source}#page={first_page_in_answer}"
        )
        st.markdown(f"Link to answer page(s): {page_url}")

      
# Author Info Section
st.markdown("---")
st.markdown("## 🧑‍🏫 Advisor Info")

authors = paper.metadata.get("Authors", "").split(", ")

for author in authors:
    with st.expander(f"🔍 {author.strip()}"):
        with st.spinner("Looking up advisor info..."):
            try:
                info_list = advisor_lookup(author.strip())
                if not info_list:
                    st.info("No advisor info found.")
                else:
                    for i, (url, info) in enumerate(info_list):
                        with st.expander(f"🔗 Source {i+1}: {url}"):
                            st.markdown(f"[Open Website]({url})", unsafe_allow_html=True)
                            st.markdown("```markdown\n" + info.strip() + "\n```")
            except Exception as e:
                st.error(f"Failed to fetch info for {author.strip()}: {e}")
