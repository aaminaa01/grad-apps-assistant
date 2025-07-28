# 🧠 Research Paper Q&A + 🧑‍🏫 Advisor Finder

This project lets you:
- 🔍 Search for and download research papers
- 💬 Ask questions about their content using LLMs (RAG)
- 🧑‍🏫 Explore author information and graduate supervision details

---

## 📁 Project Structure

```bash
.
├── backend
│   ├── advisor_info
│   │   ├── extract.py
│   │   ├── main.py
│   │   ├── scrape.py
│   │   └── search.py
│   └── paper_finder
│       ├── main.py
│       ├── rag_script.py
│       └── retreive_papers.py
├── directory-structure.md
├── docker-compose.yml
├── Dockerfile
├── pages
│   └── qna_page.py
├── README.md
└── requirements.txt
```

---

## 🚀 Local Setup

### 1. Clone the repository
```bash
git clone https://gitlab.com/aaminak/grad-apps-assistant.git
cd grad-apps-assistant
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add your API keys
Create a .env file in the project root and add:
```bash
GOOGLE_API_KEY=your_google_gemini_api_key
SCRAPINGANT_API_KEY=your_scrapingant_api_key
TAVILY_API_KEY=your_tavily_api_key
```
You can use .env.example as a starting point:

```bash
cp .env.example .env
```

### 5. Run the Streamlit app
```bash
streamlit run main.py
``` 

Visit: http://localhost:8501

---

## 🚀 Dockerised Setup

Run the following commands:
```bash
docker compose build
docker compose up
```

---
## Next Optimizations

- Improve latency of answer retrieval + website scraping
- Refine scraping logic to only include most useful websites