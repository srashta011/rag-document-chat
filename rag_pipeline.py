import os
import google.generativeai as genai
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

class RAGPipeline:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = None
        
        try:
            self.collection = self.client.get_collection("documents")
        except:
            pass
    
    def get_embeddings(self, texts):
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=texts,
            task_type="retrieval_document"
        )
        return result["embedding"]
    
    def query(self, question, k=3):
        if self.collection is None:
            return []
        
        question_embedding = self.get_embeddings([question])[0]
        results = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=k
        )
        return results["documents"][0] if results["documents"] else []
    
    def answer(self, question, context):
        prompt = f"""
You are a helpful assistant. Answer the question using ONLY the context below.

Context:
{context}

Question: {question}

Answer based ONLY on the context. If the answer is not in the context, say "I don't have this information."
"""
        model = genai.GenerativeModel("gemini-1.5-pro")
        response = model.generate_content(prompt)
        return response.text