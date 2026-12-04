# LexiVault Document Studio 📄🤖

**🔴 [Click here to view the Live Dashboard](https://rag-document-chat-lexivault.streamlit.app/)**

A smart, conversational RAG (Retrieval-Augmented Generation) system that brings your PDFs to life. Upload a document, ask questions, and get accurate, AI-powered answers grounded in your own data.

## 🚀 Features

*   **Upload PDF Documents:** Easily ingest your own PDFs directly through the web interface.
*   **Conversational Q&A:** Ask questions in natural language about the content of your documents.
*   **AI-Powered Answers:** Leverages Google Gemini for both embeddings and answer generation.
*   **Semantic Search:** Uses ChromaDB to store and retrieve the most relevant chunks of text.
*   **Clean Interface:** A simple, intuitive UI built with Streamlit.

## 🛠️ Tech Stack

*   **Language:** Python 3.8+
*   **Frontend:** Streamlit
*   **LLM & Embeddings:** Google Gemini
*   **Vector Database:** ChromaDB
*   **PDF Processing:** PyPDF2

## 📂 Project Structure

```text
rag-document-chat/
├── app.py                  # Main Streamlit application
├── ingest.py               # PDF processing and chunking
├── rag_pipeline.py         # RAG logic (retrieval + generation)
├── utils.py                # Helper functions
├── requirements.txt        # Project dependencies
└── .env                    # API key (local only)
⚙️ Installation & Setup
1. Clone the repository
bash
git clone https://github.com/srashta011/rag-document-chat.git
cd rag-document-chat
2. Install dependencies
bash
pip install -r requirements.txt
3. Configure Environment Variables
Create a .env file in the root directory and add your Google API key:

env
GOOGLE_API_KEY=your_key_here
4. Run the Application
bash
streamlit run app.py
🧠 How It Works
Ingestion: You upload a PDF, and the system extracts the text, splitting it into manageable chunks.

Embedding: Each chunk is converted into a vector embedding using Google Gemini.

Storage: These embeddings are stored in ChromaDB for fast semantic searching.

Retrieval: When you ask a question, the system searches ChromaDB for the most relevant text chunks.

Generation: The retrieved chunks and your question are sent to Gemini, which generates an accurate, context-aware answer.

☁️ Deployment
Streamlit Cloud
Push your code to GitHub.

Go to share.streamlit.io and sign in with GitHub.

Click Create app and select this repository.

Set the main file path to app.py.

Go to Advanced settings -> Secrets and add:

toml
GOOGLE_API_KEY = "your_actual_api_key_here"
Click Deploy.

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

Acknowledgments
Google Gemini AI

Streamlit

ChromaDB

text

---
