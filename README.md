# LexiVault Document Studio 📄🤖

**🔴 [Click here to view the Live App](https://rag-document-chat-lexivault.streamlit.app/)**

A Retrieval-Augmented Generation (RAG) application for asking questions about your documents. Upload PDF, TXT or Markdown files and get answers from Google Gemini, with the retrieved source passages shown.

> **📌 Note:** Do not upload private or sensitive documents to a shared deployment. All sessions on the same running app share one document store, and document text is sent to the Gemini API.

## 🏗️ Architecture & Workflow

1. **Upload:** Files are identified by a SHA-256 hash, so already indexed files are skipped.
2. **Extraction:** pypdf reads PDFs page by page; TXT and Markdown files are read as text.
3. **Chunking:** Text is split into chunks of up to 450 words with a 75-word overlap, preferring sentence endings.
4. **Embedding:** Chunks are embedded with `gemini-embedding-2`, using up to 4 parallel threads.
5. **Storage:** Text, vectors and metadata are stored in an in-memory ChromaDB collection.
6. **Retrieval:** The question is embedded and the closest chunks are retrieved.
7. **Generation:** `gemini-3.5-flash-lite` streams an answer using the retrieved passages and recent chat messages.

## ✨ Features

* Multiple file upload (PDF, TXT, Markdown)
* Question answering with streamed responses
* Expandable source passages with file name, page and chunk number
* Filtering answers to selected documents
* Adjustable retrieval depth (1 to 12 chunks, default 4)
* Strict source grounding option
* Suggested prompts, chat reset and index clearing

## 🛠️ Tech Stack

* **Language:** Python
* **Frontend:** Streamlit
* **LLM & Embeddings:** Google Gemini API (`google-genai`)
* **Vector Database:** ChromaDB
* **PDF Processing:** pypdf
* **Configuration:** python-dotenv, Streamlit Secrets

## 📂 Project Structure

```text
rag-document-chat/
├── app.py              # Streamlit interface and session state
├── ingest.py           # Text extraction and chunking
├── rag_pipeline.py     # Embedding, retrieval and generation
├── utils.py            # Temporary file helpers
├── requirements.txt    # Project dependencies
├── .gitignore
├── LICENSE
└── README.md
```

## ⚙️ Installation & Setup

```bash
git clone https://github.com/srashta011/rag-document-chat.git
cd rag-document-chat
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```text
GEMINI_API_KEY=your_key_here
```

`GOOGLE_API_KEY` also works.

## 🎯 How to Use

```bash
streamlit run app.py
```

1. Open **Document Library**, upload files and click **Process & Index Files**.
2. Ask questions in **Chat Workspace**.
3. Adjust options in **Retrieval Settings**.

## ☁️ Deployment

On Streamlit Community Cloud, set the main file to `app.py` and add this under Secrets:

```toml
GEMINI_API_KEY = "your_key_here"
```

## 🚀 Future Improvements

* Separate document storage for each user
* Evaluate retrieval and answer quality
* Add OCR for scanned documents
* Add automated tests

## 📄 License

This project is licensed under the MIT License.
