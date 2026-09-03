# RAG-Document-Chat
A smart RAG system that brings your PDFs to life with conversational AI.

## Features

- Upload PDF documents
- Ask questions about your content
- Get AI-powered answers using Google Gemini
- Simple and clean interface

## Tech Stack

- Python 3.8+ - Core language
- Streamlit - Web interface
- Google Gemini - Embeddings + LLM
- ChromaDB - Vector database
- PyPDF2 - PDF processing

## Installation

Clone the repository:
git clone https://github.com/srashta011/RAG-Document-Chat.git
cd RAG-Document-Chat

Install dependencies:
pip install -r requirements.txt

Create .env file with your API key:
GOOGLE_API_KEY=your_key_here

Run the app:
streamlit run app.py

## How It Works

1. Upload a PDF
2. Text is extracted and split into chunks
3. Chunks are converted to embeddings using Gemini
4. Stored in ChromaDB for semantic search
5. Ask a question, retrieve relevant chunks, Gemini generates answer

## Project Structure

RAG-Document-Chat/
├── app.py              Main application
├── ingest.py           PDF processing
├── rag_pipeline.py     RAG logic
├── utils.py            Helpers
├── requirements.txt    Dependencies
└── .env               API key (local only)

## Deployment

1. Push code to GitHub
2. Go to share.streamlit.io
3. Sign in with GitHub
4. Select your repository and click Deploy
5. Add GOOGLE_API_KEY in Settings -> Secrets

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- Google Gemini AI
- Streamlit
- ChromaDB
