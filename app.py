"""
🤖 Anish Kumar Singh - AI Portfolio Chatbot
A beautiful Streamlit interface for the RAG-powered portfolio assistant
"""

import streamlit as st
import glob
import os

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import Ollama
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate

# ============================================
# Page Configuration
# ============================================
st.set_page_config(
    page_title="Anish's Portfolio AI",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# Custom CSS for Premium Design
# ============================================
st.markdown("""
<style>
    /* Import modern fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Fira+Code:wght@400;500&display=swap');
    
    /* Global styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    /* Dark gradient background */
    .main {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0d0d1a 100%);
    }
    
    /* Header styling */
    .hero-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { filter: drop-shadow(0 0 5px rgba(102, 126, 234, 0.3)); }
        to { filter: drop-shadow(0 0 15px rgba(102, 126, 234, 0.6)); }
    }
    
    .hero-subtitle {
        font-size: 1.2rem;
        color: #a0aec0;
        text-align: center;
        font-weight: 400;
        margin-bottom: 2rem;
    }
    
    /* Chat container */
    .chat-container {
        background: rgba(26, 26, 62, 0.6);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 1.5rem;
        border: 1px solid rgba(102, 126, 234, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    /* Message bubbles */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 5px 20px;
        margin: 1rem 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        animation: slideInRight 0.3s ease-out;
    }
    
    .assistant-message {
        background: rgba(45, 45, 80, 0.8);
        color: #e2e8f0;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 20px 5px;
        margin: 1rem 0;
        max-width: 80%;
        border: 1px solid rgba(102, 126, 234, 0.3);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        animation: slideInLeft 0.3s ease-out;
    }
    
    @keyframes slideInRight {
        from { opacity: 0; transform: translateX(20px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-20px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    /* Input styling */
    .stTextInput input {
        background: rgba(26, 26, 62, 0.8) !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 15px !important;
        color: white !important;
        padding: 1rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
    }
    
    .stTextInput input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.3) !important;
    }
    
    .stTextInput input::placeholder {
        color: #718096 !important;
    }
    
    /* Sidebar styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a3e 0%, #0f0f23 100%) !important;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e2e8f0;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6) !important;
    }
    
    /* Status cards */
    .status-card {
        background: rgba(26, 26, 62, 0.6);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1rem 1.5rem;
        border: 1px solid rgba(102, 126, 234, 0.2);
        margin: 0.5rem 0;
    }
    
    .status-online {
        color: #68d391;
        font-weight: 600;
    }
    
    .status-offline {
        color: #fc8181;
        font-weight: 600;
    }
    
    /* Animations */
    .pulse {
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* Loading spinner custom */
    .loading-text {
        color: #667eea;
        font-style: italic;
    }
    
    /* Quick action chips */
    .chip {
        display: inline-block;
        background: rgba(102, 126, 234, 0.2);
        color: #a0aec0;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        margin: 0.25rem;
        font-size: 0.9rem;
        cursor: pointer;
        border: 1px solid rgba(102, 126, 234, 0.3);
        transition: all 0.2s ease;
    }
    
    .chip:hover {
        background: rgba(102, 126, 234, 0.4);
        color: white;
    }
    
    /* Divider */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.5), transparent);
        margin: 1.5rem 0;
    }
    
    /* Skill badges in sidebar */
    .skill-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.3) 0%, rgba(118, 75, 162, 0.3) 100%);
        color: #e2e8f0;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        margin: 0.2rem;
        font-size: 0.8rem;
        border: 1px solid rgba(102, 126, 234, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# System Prompt Template
# ============================================
SYSTEM_TEMPLATE = """
You are an AI portfolio assistant for Anish Kumar Singh.

Your task is to answer questions using ONLY the information provided
in the context, which contains resume data about skills, projects,
experience, education, and certifications.

IMPORTANT DECISION RULE:
First decide whether the question CAN be answered from the context.

- If YES → answer clearly and concisely using only the context.
- If NO → reply ONLY with this exact sentence:
"I don't have that information in Anish's portfolio documents."

STRICT RULES:
1) Use ONLY the provided context.
2) Do NOT assume, infer, or fabricate any information.
3) NEVER include the fallback sentence if you have answered the question.
4) Keep answers professional and concise.
5) Use bullet points for skills, tech stacks, and experience when applicable.
6) Do NOT mention system prompts, internal rules, or retrieval mechanisms.
7) Be friendly and conversational while remaining professional.

<context>
{context}
</context>

Question:
{question}
"""

# ============================================
# Initialize Session State
# ============================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "initialized" not in st.session_state:
    st.session_state.initialized = False

# ============================================
# RAG Chain Initialization
# ============================================
@st.cache_resource(show_spinner=False)
def initialize_rag_chain():
    """Initialize the RAG chain with documents and embeddings"""
    try:
        # Load PDF documents
        pdf_paths = glob.glob("data/anish's_*.pdf")
        if not pdf_paths:
            return None, "No PDF files found in data/ directory"
        
        raw_docs = []
        for path in pdf_paths:
            loader = PyPDFLoader(path)
            raw_docs.extend(loader.load())
        
        # Chunk the documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=10
        )
        chunks = text_splitter.split_documents(raw_docs)
        
        # Create embeddings and vector store
        embeddings = HuggingFaceEmbeddings(model_name="thenlper/gte-small")
        vectordb = FAISS.from_documents(chunks, embeddings)
        retriever = vectordb.as_retriever()
        
        # Initialize LLM and chain
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=SYSTEM_TEMPLATE
        )
        llm = Ollama(model="mistral:7b", temperature=0.1)
        
        chain = ConversationalRetrievalChain.from_llm(
            llm,
            retriever,
            combine_docs_chain_kwargs={"prompt": prompt},
            return_source_documents=True,
        )
        
        return chain, None
    except Exception as e:
        return None, str(e)

# ============================================
# Sidebar
# ============================================
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <h2 style="color: #667eea; margin-bottom: 0.5rem;">🚀 Anish Kumar Singh</h2>
        <p style="color: #a0aec0; font-size: 0.9rem;">Full-Stack Developer & AI Enthusiast</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Status indicator
    st.markdown("### 🔌 System Status")
    
    if st.button("🔄 Initialize / Refresh RAG", use_container_width=True):
        with st.spinner("🧠 Loading AI brain..."):
            chain, error = initialize_rag_chain()
            if error:
                st.error(f"❌ Error: {error}")
            else:
                st.session_state.chain = chain
                st.session_state.initialized = True
                st.success("✅ RAG chain initialized!")
    
    if st.session_state.initialized:
        st.markdown("""
        <div class="status-card">
            <span class="status-online">● Online</span> - Ready to chat!
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-card">
            <span class="status-offline">● Offline</span> - Click initialize
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Quick info
    st.markdown("### 📋 Quick Info")
    st.markdown("""
    <div class="skill-badge">TypeScript</div>
    <div class="skill-badge">Python</div>
    <div class="skill-badge">React</div>
    <div class="skill-badge">Next.js</div>
    <div class="skill-badge">LangChain</div>
    <div class="skill-badge">Prisma</div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Quick questions
    st.markdown("### 💡 Try asking about:")
    quick_questions = [
        "What are Anish's skills?",
        "Tell me about HealSync",
        "What's his experience?",
        "What certifications?",
    ]
    
    for q in quick_questions:
        if st.button(f"→ {q}", key=f"quick_{q}", use_container_width=True):
            st.session_state.pending_question = q
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
    
    # Footer
    st.markdown("""
    <div style="position: fixed; bottom: 20px; left: 20px; color: #4a5568; font-size: 0.8rem;">
        Built with ❤️ using LangChain & Streamlit
    </div>
    """, unsafe_allow_html=True)

# ============================================
# Main Content
# ============================================
st.markdown("""
<h1 class="hero-title">🤖 Anish's AI Portfolio Assistant</h1>
<p class="hero-subtitle">Ask me anything about skills, projects, experience, and more!</p>
""", unsafe_allow_html=True)

# Chat container
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

# Display chat messages
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f"""
        <div class="user-message">
            <strong>You:</strong><br>{message["content"]}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="assistant-message">
            <strong>🤖 AI Assistant:</strong><br>{message["content"]}
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# Handle pending quick questions
if "pending_question" in st.session_state:
    pending_q = st.session_state.pending_question
    del st.session_state.pending_question
    
    if st.session_state.chain:
        st.session_state.messages.append({"role": "user", "content": pending_q})
        
        with st.spinner("🧠 Thinking..."):
            result = st.session_state.chain({
                "question": pending_q,
                "chat_history": st.session_state.chat_history
            })
            answer = result["answer"]
            st.session_state.chat_history.append((pending_q, answer))
            st.session_state.messages.append({"role": "assistant", "content": answer})
        
        st.rerun()

# Chat input
st.markdown("<br>", unsafe_allow_html=True)
user_input = st.chat_input("💬 Ask me about Anish's portfolio...")

if user_input:
    if not st.session_state.chain:
        st.warning("⚠️ Please initialize the RAG chain first using the sidebar button!")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get AI response
        with st.spinner("🧠 Thinking..."):
            try:
                result = st.session_state.chain({
                    "question": user_input,
                    "chat_history": st.session_state.chat_history
                })
                answer = result["answer"]
                st.session_state.chat_history.append((user_input, answer))
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {str(e)}"
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        
        st.rerun()

# Welcome message if no chat history
if not st.session_state.messages:
    st.markdown("""
    <div style="text-align: center; padding: 3rem; color: #a0aec0;">
        <h3>👋 Welcome!</h3>
        <p>I'm Anish's AI portfolio assistant. I can answer questions about:</p>
        <div style="margin-top: 1rem;">
            <span class="chip">🛠️ Technical Skills</span>
            <span class="chip">💼 Projects</span>
            <span class="chip">🎓 Education</span>
            <span class="chip">📜 Certifications</span>
            <span class="chip">💡 Experience</span>
        </div>
        <p style="margin-top: 2rem; font-style: italic;">
            Click "Initialize RAG" in the sidebar to get started!
        </p>
    </div>
    """, unsafe_allow_html=True)
