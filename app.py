import streamlit as st
import os
from dotenv import load_dotenv
import tempfile
from PyPDF2 import PdfReader
import google.generativeai as genai
import chromadb

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="DocMind - AI Document Assistant",
    page_icon="🧠",
    layout="wide"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .main-title {
        font-size: 4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 50%, #4facfe 100%);
        background-size: 300% 300%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradientShift 4s ease infinite;
        text-align: center;
        letter-spacing: -2px;
        padding: 2rem 0 0.5rem 0;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    .sub-title {
        color: rgba(255,255,255,0.6);
        font-size: 1.1rem;
        font-weight: 300;
        text-align: center;
        letter-spacing: 3px;
        margin-bottom: 2rem;
    }
    
    .css-1d391kg {
        background: rgba(255,255,255,0.05) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    
    .user-msg {
        background: linear-gradient(135deg, #4facfe, #f093fb);
        color: white;
        padding: 12px 20px;
        border-radius: 20px 20px 4px 20px;
        margin: 8px 0;
        max-width: 80%;
        float: right;
        clear: both;
        font-weight: 500;
        box-shadow: 0 4px 15px rgba(79,172,254,0.2);
    }
    
    .assistant-msg {
        background: rgba(255,255,255,0.08);
        backdrop-filter: blur(10px);
        color: #e0e0e0;
        padding: 12px 20px;
        border-radius: 20px 20px 20px 4px;
        margin: 8px 0;
        max-width: 80%;
        float: left;
        clear: both;
        border: 1px solid rgba(255,255,255,0.06);
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .stTextInput > div > div > input {
        border-radius: 50px !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        background: rgba(255,255,255,0.05) !important;
        backdrop-filter: blur(10px);
        color: white !important;
        padding: 0.8rem 1.5rem !important;
        font-size: 0.95rem !important;
    }
    
    .stTextInput > div > div > input::placeholder {
        color: rgba(255,255,255,0.3) !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #4facfe 0%, #f5576c 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
        box-shadow: 0 4px 15px rgba(79,172,254,0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(245,87,108,0.4);
    }
    
    .info-box {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        color: rgba(255,255,255,0.5);
        backdrop-filter: blur(10px);
    }
    
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #2ed573;
        animation: pulse 2s infinite;
        margin-right: 8px;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.3; }
    }
    
    .stSuccess {
        background: rgba(46,213,115,0.15) !important;
        border: 1px solid rgba(46,213,115,0.3) !important;
        color: #2ed573 !important;
        border-radius: 12px !important;
        padding: 0.8rem 1.2rem !important;
    }
    
    .stInfo {
        background: rgba(79,172,254,0.15) !important;
        border: 1px solid rgba(79,172,254,0.3) !important;
        color: #4facfe !important;
        border-radius: 12px !important;
        padding: 0.8rem 1.2rem !important;
    }
</style>
""", unsafe_allow_html=True)

# --- FUNCTIONS ---
def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def split_text(text, size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size):
        chunks.append(" ".join(words[i:i+size]))
    return chunks

def get_embedding(texts):
    result = genai.embed_content(
        model="models/gemini-embedding-001",
        content=texts,
        task_type="retrieval_document"
    )
    return result["embedding"]

def store_chunks(chunks):
    client = chromadb.PersistentClient(path="./chroma_db")
    try:
        client.delete_collection("docs")
    except:
        pass
    col = client.create_collection(name="docs")
    
    for i, chunk in enumerate(chunks):
        emb = get_embedding([chunk])[0]
        col.add(ids=[str(i)], embeddings=[emb], documents=[chunk])
    return col

def search_chunks(col, question, k=3):
    q_emb = get_embedding([question])[0]
    results = col.query(query_embeddings=[q_emb], n_results=k)
    return results["documents"][0] if results["documents"] else []

def get_answer(question, context):
    prompt = f"""
Context: {context}

Question: {question}

Instructions:
- Answer using ONLY the context above
- Be concise and clear
- If the answer is not in the context, say "I don't have this information in the document"

Answer:
"""
    # Using gemini-3.6-flash (available in your list!)
    model = genai.GenerativeModel("models/gemini-3.6-flash")
    response = model.generate_content(prompt)
    return response.text

# --- UI ---
st.markdown('<div class="main-title">DocMind</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">✦ AI-POWERED DOCUMENT INTELLIGENCE ✦</div>', unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 📄 Upload Document")
    file = st.file_uploader("Choose a PDF", type="pdf", label_visibility="collapsed")
    
    if file:
        if st.button("🚀 Process Document"):
            with st.spinner("🔍 Analyzing..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(file.getvalue())
                    tmp_path = tmp.name
                
                text = read_pdf(tmp_path)
                chunks = split_text(text)
                col = store_chunks(chunks)
                
                st.session_state.col = col
                st.session_state.messages = []
                st.session_state.filename = file.name
                
                os.unlink(tmp_path)
                st.success(f"✅ {file.name} ready!")
                st.info(f"📊 {len(chunks)} chunks indexed")
    
    if st.session_state.get("col"):
        st.markdown("---")
        st.markdown(f"""
        <div style="padding:1rem;background:rgba(255,255,255,0.03);border-radius:12px;border:1px solid rgba(255,255,255,0.05);">
            <div style="color:rgba(255,255,255,0.5);font-size:0.85rem;">
                <span class="status-dot"></span> System Ready
            </div>
            <div style="color:rgba(255,255,255,0.3);font-size:0.75rem;margin-top:0.3rem;">
                📄 {st.session_state.get('filename', '')}
            </div>
        </div>
        """, unsafe_allow_html=True)

# --- MAIN CHAT ---
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.col = None

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div class='user-msg'>🧑 {msg['content']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='assistant-msg'>🧠 {msg['content']}</div>", unsafe_allow_html=True)

if st.session_state.col:
    q = st.chat_input("💬 Ask anything about your document...")
    if q:
        st.session_state.messages.append({"role": "user", "content": q})
        st.markdown(f"<div class='user-msg'>🧑 {q}</div>", unsafe_allow_html=True)
        
        with st.spinner("🧠 Thinking..."):
            docs = search_chunks(st.session_state.col, q)
            if docs:
                ans = get_answer(q, "\n".join(docs))
                st.markdown(f"<div class='assistant-msg'>🧠 {ans}</div>", unsafe_allow_html=True)
                st.session_state.messages.append({"role": "assistant", "content": ans})
            else:
                st.markdown("<div class='assistant-msg'>🧠 No relevant information found in the document.</div>", unsafe_allow_html=True)
                st.session_state.messages.append({"role": "assistant", "content": "No relevant information found in the document."})
else:
    st.markdown("""
    <div class="info-box">
        <div style="font-size:3rem;margin-bottom:1rem;">🧠</div>
        <div style="font-size:1.1rem;margin-bottom:0.5rem;">Ready to explore your documents</div>
        <div style="font-size:0.9rem;">Upload a PDF using the sidebar to get started</div>
    </div>
    """, unsafe_allow_html=True)