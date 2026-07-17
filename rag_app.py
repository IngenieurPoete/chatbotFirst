"""
RAG (Retrieval-Augmented Generation) — Système complet
ISMAGI — Module NLP — CI2 IA & BI-DS

CONCEPT CLÉ : Un LLM seul répond depuis sa mémoire (peut halluciner).
Un RAG lui donne d'abord des extraits pertinents du document AVANT de répondre.
→ La réponse est ancrée dans ton document, pas inventée.
"""

import streamlit as st
import fitz  # PyMuPDF : lit les fichiers PDF
import os
import time

# LangChain : framework qui orchestre tout le pipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ChromaDB via LangChain : base vectorielle locale (stockage sur disque)
from langchain_community.vectorstores import Chroma

# Sentence-Transformers : modèle d'embedding open-source, tourne 100% en local
from langchain_community.embeddings import HuggingFaceEmbeddings

# Ollama : interface avec ton LLM local
from langchain_community.llms import Ollama

# Pour construire des prompts personnalisés
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough


# ─────────────────────────────────────────────────
# CONFIGURATION — Modifie ici selon ton setup Ollama
# ─────────────────────────────────────────────────
OLLAMA_MODEL = "llama3"          
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Modèle léger, rapide, 384 dimensions
CHROMA_DIR = "./chroma_db"        # Dossier où ChromaDB sauvegarde les vecteurs
CHUNK_SIZE = 500                  # Taille d'un chunk en caractères
CHUNK_OVERLAP = 50                # Chevauchement entre chunks (évite de couper une idée)
TOP_K = 3                         # Nombre de chunks retournés par la recherche


# ─────────────────────────────────────────────────
# FONCTIONS DU PIPELINE RAG
# ─────────────────────────────────────────────────

def extraire_texte_pdf(pdf_bytes):
    """
    ÉTAPE 1 : EXTRACTION
    PyMuPDF ouvre le PDF depuis les bytes uploadés par Streamlit.
    On itère sur chaque page et on concatène le texte.
    Résultat : une grande chaîne de caractères = le texte brut du document.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    texte_complet = ""
    for numero_page, page in enumerate(doc):
        texte_page = page.get_text()
        texte_complet += f"\n[Page {numero_page + 1}]\n{texte_page}"
    doc.close()
    return texte_complet


def decouper_en_chunks(texte):
    """
    ÉTAPE 2 : CHUNKING (découpage)
    Le texte est trop long pour être mis dans un prompt LLM d'un coup.
    On le découpe en petits morceaux (chunks) de CHUNK_SIZE caractères.
    
    RecursiveCharacterTextSplitter découpe intelligemment :
    d'abord aux paragraphes, puis aux phrases, puis aux espaces.
    Le CHUNK_OVERLAP fait chevaucher les chunks → une idée ne sera jamais coupée.
    
    Résultat : liste de Document LangChain, chacun avec son contenu texte.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "]  # Ordre de préférence pour couper
    )
    chunks = splitter.create_documents([texte])
    return chunks


def creer_base_vectorielle(chunks):
    """
    ÉTAPE 3 : EMBEDDINGS + STOCKAGE
    
    Pour chaque chunk (texte), on génère un vecteur de 384 nombres (embedding).
    Ce vecteur représente le SENS sémantique du texte.
    
    Exemple : "voiture" et "automobile" auront des vecteurs très proches.
    C'est ça la magie : on cherche par sens, pas par mots-clés.
    
    ChromaDB stocke ces vecteurs sur disque (persist_directory).
    Au prochain lancement, on n'a pas besoin de recréer les embeddings.
    """
    # Modèle d'embedding local (téléchargé une fois, mis en cache)
    modele_embedding = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}  # "cuda" si tu as un GPU
    )
    
    # Crée la base vectorielle et la persiste sur disque
    base_vectorielle = Chroma.from_documents(
        documents=chunks,
        embedding=modele_embedding,
        persist_directory=CHROMA_DIR
    )
    
    return base_vectorielle


def charger_base_vectorielle():
    """
    Recharge une base vectorielle déjà créée depuis le disque.
    Évite de recalculer les embeddings à chaque lancement.
    """
    modele_embedding = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )
    base_vectorielle = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=modele_embedding
    )
    return base_vectorielle


def creer_pipeline_rag(base_vectorielle):
    """
    ÉTAPE 4 : PIPELINE RAG COMPLET
    
    Le Retriever : transforme la question en vecteur, cherche les TOP_K chunks
    les plus similaires dans ChromaDB (similarité cosine).
    
    Le LLM Ollama : reçoit [question + chunks pertinents] et génère une réponse.
    
    Construit une chaîne personnalisée qui orchestre : Retriever → contexte → LLM → réponse.
    """
    # LLM local via Ollama
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.1)
    # temperature=0.1 → réponses précises et peu créatives (bon pour Q&A documentaire)
    
    # Convertit la base vectorielle en "retriever"
    retriever = base_vectorielle.as_retriever(
        search_kwargs={"k": TOP_K}  # Retourne les 3 chunks les plus proches
    )
    
    # Crée un prompt personnalisé
    prompt_template = """Tu es un assistant expert. Utilise le contexte fourni pour répondre à la question.
Si la réponse n'est pas dans le contexte, dis que tu ne peux pas répondre.

CONTEXTE:
{context}

QUESTION:
{question}

RÉPONSE:"""
    
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    # Classe pour wrapper la chaîne et retourner le format attendu
    class RAGChain:
        def __init__(self, llm, prompt, retriever):
            self.llm = llm
            self.prompt = prompt
            self.retriever = retriever
        
        def invoke(self, input_dict):
            question = input_dict.get("query", "")
            # Récupère les documents pertinents
            docs = self.retriever.invoke(question)
            # Formate le contexte à partir des documents
            context = "\n".join([doc.page_content for doc in docs])
            # Crée le prompt formaté
            formatted_prompt = self.prompt.format(context=context, question=question)
            # Appelle le LLM
            answer = self.llm.invoke(formatted_prompt)
            # Retourne le résultat dans le format attendu
            return {
                "result": answer,
                "source_documents": docs
            }
    
    # Crée et retourne la chaîne
    pipeline = RAGChain(llm, prompt, retriever)
    return pipeline


def poser_question(pipeline, question):
    """
    ÉTAPE 5 : GÉNÉRATION DE RÉPONSE
    Le pipeline fait tout en une seule ligne :
    1. Embed la question
    2. Cherche les chunks pertinents dans ChromaDB
    3. Construit le prompt : [contexte] + [question]
    4. Envoie à Ollama et retourne la réponse
    """
    debut = time.time()
    resultat = pipeline.invoke({"query": question})
    duree = time.time() - debut
    
    return {
        "reponse": resultat["result"],
        "sources": resultat["source_documents"],
        "duree": round(duree, 2)
    }


# ─────────────────────────────────────────────────
# INTERFACE STREAMLIT
# ─────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="RAG Document QA",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # ── Custom CSS for girly theme ──
    st.markdown("""
        <style>
            /* Overall theme */
            :root {
                --primary: #ff69b4;
                --secondary: #ff1493;
                --accent: #ffc0cb;
                --light: #fff0f5;
                --dark: #8b008b;
            }
            
            /* Main background */
            .main {
                background: linear-gradient(135deg, #fff0f5 0%, #ffe4e1 100%);
                padding-top: 0;
            }
            
            /* Header styling - romantic gradient */
            .header-container {
                background: linear-gradient(135deg, #ff69b4 0%, #ff1493 50%, #c71585 100%);
                padding: 50px 30px;
                border-radius: 25px;
                color: white;
                margin-bottom: 40px;
                box-shadow: 0 8px 25px rgba(255, 105, 180, 0.4);
                border: 3px solid #fff0f5;
                text-align: center;
            }
            
            .header-title {
                font-size: 3em;
                font-weight: 900;
                margin: 0;
                padding: 0;
                text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
                letter-spacing: 2px;
            }
            
            .header-subtitle {
                font-size: 1.1em;
                opacity: 0.95;
                margin-top: 12px;
                font-style: italic;
            }
            
            /* Question container - soft pink */
            .question-container {
                background: linear-gradient(135deg, #ffc0cb 0%, #ffb6c1 100%);
                padding: 30px 25px;
                border-radius: 20px;
                margin: 20px 0;
                border-left: 6px solid #ff1493;
                box-shadow: 0 4px 15px rgba(255, 105, 180, 0.2);
            }
            
            /* Answer container - lavender */
            .answer-container {
                background: linear-gradient(135deg, #ffe4f5 0%, #f0e6ff 100%);
                padding: 28px 25px;
                border-radius: 20px;
                margin: 15px 0;
                border-left: 6px solid #da70d6;
                box-shadow: 0 4px 15px rgba(218, 112, 214, 0.2);
            }
            
            /* Sources container - light orchid */
            .sources-container {
                background: linear-gradient(135deg, #f8f0ff 0%, #fff0fb 100%);
                padding: 20px 25px;
                border-radius: 15px;
                border-left: 5px solid #da70d6;
                margin-top: 15px;
                box-shadow: 0 2px 10px rgba(218, 112, 214, 0.15);
            }
            
            /* Buttons */
            .stButton>button {
                background: linear-gradient(135deg, #ff69b4 0%, #ff1493 100%) !important;
                color: white !important;
                border: 2px solid #ff1493 !important;
                border-radius: 15px !important;
                font-weight: bold !important;
                font-size: 1.05em !important;
                padding: 12px 28px !important;
                box-shadow: 0 4px 12px rgba(255, 105, 180, 0.3) !important;
                transition: all 0.3s ease !important;
            }
            
            .stButton>button:hover {
                box-shadow: 0 6px 20px rgba(255, 105, 180, 0.5) !important;
                transform: translateY(-2px) !important;
            }
            
            /* Input fields */
            .stTextInput>div>div>input {
                border-radius: 15px !important;
                border: 2px solid #ff69b4 !important;
                background: #fff0f5 !important;
                color: #8b008b !important;
                padding: 12px 15px !important;
                font-size: 1em !important;
            }
            
            .stTextInput>div>div>input:focus {
                border-color: #ff1493 !important;
                box-shadow: 0 0 0 3px rgba(255, 105, 180, 0.2) !important;
            }
            
            /* Slider */
            .stSlider {
                border-radius: 15px;
            }
            
            /* Cards and containers */
            .stContainer {
                border-radius: 20px;
                border: 2px solid #ffb6d9 !important;
                box-shadow: 0 4px 15px rgba(255, 105, 180, 0.15);
            }
            
            /* Expander */
            .streamlit-expanderHeader {
                background: linear-gradient(135deg, #ffc0cb 0%, #ffb6c1 100%) !important;
                border-radius: 12px !important;
                color: #8b008b !important;
                font-weight: bold !important;
            }
            
            /* Metrics */
            .stMetric {
                background: linear-gradient(135deg, #fff0f5 0%, #ffe4f5 100%);
                padding: 20px;
                border-radius: 18px;
                border: 2px solid #ffb6d9;
                box-shadow: 0 4px 12px rgba(255, 105, 180, 0.2);
            }
            
            .stMetricLabel {
                color: #8b008b !important;
                font-weight: bold !important;
            }
            
            .stMetricValue {
                color: #ff1493 !important;
                font-weight: bold !important;
            }
            
            /* Sidebar */
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #fff0f5 0%, #ffe4e1 100%);
                border-right: 3px solid #ff69b4;
            }
            
            /* Dividers */
            hr {
                border: 2px solid #ffb6d9 !important;
            }
            
            /* Success/Info boxes */
            .stSuccess {
                background: linear-gradient(135deg, #ffe0ec 0%, #fff0f5 100%) !important;
                border: 2px solid #ff69b4 !important;
                border-radius: 15px !important;
                color: #8b008b !important;
            }
            
            .stInfo {
                background: linear-gradient(135deg, #f0e6ff 0%, #ffe4f5 100%) !important;
                border: 2px solid #da70d6 !important;
                border-radius: 15px !important;
                color: #8b008b !important;
            }
            
            .stWarning {
                background: linear-gradient(135deg, #fff5e6 0%, #ffe0cc 100%) !important;
                border: 2px solid #ffb347 !important;
                border-radius: 15px !important;
                color: #8b4513 !important;
            }
            
            /* Text styling */
            h1, h2, h3 {
                color: #8b008b !important;
                font-weight: 900 !important;
            }
            
            .stCaption {
                color: #c71585 !important;
                font-style: italic !important;
            }
        </style>
    """, unsafe_allow_html=True)
    
    # ── Header ──
    st.markdown("""
        <div class="header-container">
            <div class="header-title">✨ RAG Document Q&A ✨</div>
            <div class="header-subtitle">💕 Intelligent retrieval for beautiful answers 💕</div>
        </div>
    """, unsafe_allow_html=True)
    
    # ── SIDEBAR ──
    with st.sidebar:
        st.markdown("### 🌸 Document Magic")
        pdf_upload = st.file_uploader("📤 Upload your PDF", type=["pdf"], label_visibility="collapsed")
        
        st.divider()
        st.markdown("### 💖 Settings")
        top_k = st.slider("🎀 Retrieved chunks", 1, 6, TOP_K, help="How many cute chunks to retrieve")
        afficher_sources = st.toggle("💬 Show sources", value=True, help="Display the sources")
        
        st.divider()
        st.markdown("### 🎀 System Info")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("🤖 LLM", OLLAMA_MODEL, label_visibility="collapsed")
        with col2:
            st.metric("🧠 Embeddings", EMBEDDING_MODEL.split('-')[0], label_visibility="collapsed")
        
        st.divider()
        st.markdown("""
            ### 💕 How it works
            1️⃣ **Upload** your PDF beautifully  
            2️⃣ **Index** it with care  
            3️⃣ **Ask** your questions sweetly  
            4️⃣ **Get** gorgeous answers
            
            ✨ We find relevant passages and craft beautiful answers just for you!
        """)
    
    # ── Initialization ──
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "indexe" not in st.session_state:
        st.session_state.indexe = False
    if "nb_chunks" not in st.session_state:
        st.session_state.nb_chunks = 0
    if "historique" not in st.session_state:
        st.session_state.historique = []
    
    # ── INDEXING SECTION ──
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if pdf_upload is not None and not st.session_state.indexe:
            st.info(f"💖 File loaded: **{pdf_upload.name}** ({pdf_upload.size // 1024} KB)")
            
            if st.button("✨ Index Document", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Extract
                    status_text.text("📖 Reading your beautiful document...")
                    progress_bar.progress(20)
                    texte = extraire_texte_pdf(pdf_upload.read())
                    nb_chars = len(texte)
                    
                    # Chunk
                    status_text.text("✂️ Creating cute chunks...")
                    progress_bar.progress(40)
                    chunks = decouper_en_chunks(texte)
                    st.session_state.nb_chunks = len(chunks)
                    
                    # Embeddings
                    status_text.text("🧠 Generating magical embeddings...")
                    progress_bar.progress(70)
                    base = creer_base_vectorielle(chunks)
                    
                    # Pipeline
                    status_text.text("💫 Connecting to the magic...")
                    progress_bar.progress(90)
                    st.session_state.pipeline = creer_pipeline_rag(base)
                    
                    progress_bar.progress(100)
                    st.session_state.indexe = True
                    
                    # Success message
                    st.success("💕 Indexing complete! Ready for your questions!")
                    col_stat1, col_stat2, col_stat3 = st.columns(3)
                    with col_stat1:
                        st.metric("Characters", f"{nb_chars:,}")
                    with col_stat2:
                        st.metric("Chunks", st.session_state.nb_chunks)
                    with col_stat3:
                        st.metric("Chunk Size", f"{CHUNK_SIZE} chars")
                    
                    st.rerun()
                except Exception as e:
                    st.error(f"💔 Error: {str(e)}")
        
        elif st.session_state.indexe:
            st.markdown("""
                <div style="background: linear-gradient(135deg, #ff69b4 0%, #ff1493 100%); 
                            padding: 25px; border-radius: 20px; text-align: center; border: 3px solid #fff0f5;">
                    <h3 style="color: white; margin: 0; font-size: 1.5em;">💕 Document Ready!</h3>
                    <p style="color: white; margin: 10px 0 0 0;"><strong>{}</strong> chunks indexed beautifully</p>
                </div>
            """.format(st.session_state.nb_chunks), unsafe_allow_html=True)
            
            if st.button("🔄 Index New Document", use_container_width=True):
                st.session_state.indexe = False
                st.session_state.pipeline = None
                st.session_state.historique = []
                import shutil
                if os.path.exists(CHROMA_DIR):
                    shutil.rmtree(CHROMA_DIR)
                st.rerun()
        
        else:
            st.markdown("""
                <div style="background: linear-gradient(135deg, #ffc0cb 0%, #ffb6c1 100%); 
                            padding: 40px; border-radius: 20px; text-align: center; border: 3px solid #ff1493;">
                    <h3 style="color: #8b008b; margin: 0; font-size: 1.8em;">👈 Let's Begin!</h3>
                    <p style="color: #8b008b; margin: 10px 0 0 0; font-size: 1.1em;">Upload a PDF from the sidebar to start your journey 💕</p>
                </div>
            """, unsafe_allow_html=True)
    
    # ── QUESTIONS SECTION ──
    if st.session_state.indexe and st.session_state.pipeline:
        st.divider()
        
        st.markdown("### 💬 Ask Me Anything")
        
        # Quick examples
        col_ex1, col_ex2, col_ex3 = st.columns(3)
        exemples = [
            ("🎯 Main Topic", "What is the main subject of this document?"),
            ("📋 Summary", "Summarize the key points in 3 lines."),
            ("🎓 Conclusions", "What are the main conclusions?")
        ]
        
        for col, (label, ex) in zip([col_ex1, col_ex2, col_ex3], exemples):
            with col:
                if st.button(label, key=f"ex_{label}", use_container_width=True, help=ex):
                    st.session_state.question_input = ex
        
        # Question input
        question = st.text_input(
            "Your question:",
            key="question_input",
            placeholder="Ask anything about your document... 💕",
            label_visibility="collapsed"
        )
        
        col_btn1, col_btn2 = st.columns([3, 1])
        with col_btn1:
            submit = st.button("💖 Get Answer", type="primary", use_container_width=True, disabled=not question)
        
        if submit and question:
            with st.spinner(f"✨ Searching {st.session_state.nb_chunks} chunks + generating with {OLLAMA_MODEL}... 💕"):
                # Create pipeline with sidebar top_k
                base = charger_base_vectorielle()
                base_retriever = base.as_retriever(search_kwargs={"k": top_k})
                llm = Ollama(model=OLLAMA_MODEL, temperature=0.1)
                
                # Create personalized prompt
                prompt_template = """Tu es un assistant expert. Utilise le contexte fourni pour répondre à la question.
Si la réponse n'est pas dans le contexte, dis que tu ne peux pas répondre.

CONTEXTE:
{context}

QUESTION:
{question}

RÉPONSE:"""
                
                prompt = PromptTemplate(
                    template=prompt_template,
                    input_variables=["context", "question"]
                )
                
                # RAG Chain class
                class RAGChain:
                    def __init__(self, llm, prompt, retriever):
                        self.llm = llm
                        self.prompt = prompt
                        self.retriever = retriever
                    
                    def invoke(self, input_dict):
                        question = input_dict.get("query", "")
                        docs = self.retriever.invoke(question)
                        context = "\n".join([doc.page_content for doc in docs])
                        formatted_prompt = self.prompt.format(context=context, question=question)
                        answer = self.llm.invoke(formatted_prompt)
                        return {
                            "result": answer,
                            "source_documents": docs
                        }
                
                pipeline_temp = RAGChain(llm, prompt, base_retriever)
                resultat = poser_question(pipeline_temp, question)
            
            # Add to history
            st.session_state.historique.insert(0, {
                "question": question,
                "reponse": resultat["reponse"],
                "sources": resultat["sources"],
                "duree": resultat["duree"]
            })
        
        # ── HISTORY DISPLAY ──
        if st.session_state.historique:
            st.divider()
            st.markdown("### 📜 Our Conversation")
            
            for i, item in enumerate(st.session_state.historique):
                with st.container(border=True):
                    col_q, col_time = st.columns([4, 1])
                    
                    with col_q:
                        st.markdown(f"**❓ {item['question']}**")
                    with col_time:
                        st.caption(f"⏱️ {item['duree']}s")
                    
                    st.markdown(f"**💕 {item['reponse']}**")
                    
                    # Sources
                    if afficher_sources and item["sources"]:
                        with st.expander(f"📎 Sources ({len(item['sources'])} chunks)", expanded=False):
                            for j, doc in enumerate(item["sources"]):
                                st.markdown(f"**📄 Chunk {j+1}**")
                                preview = doc.page_content[:250] + "..." if len(doc.page_content) > 250 else doc.page_content
                                st.caption(preview)
                                st.divider()
        
        # ── EVALUATION SECTION ──
        if len(st.session_state.historique) >= 1:
            st.divider()
            st.markdown("### � Rate the Love")
            
            scores = {"Relevant": 0, "Partial": 0, "Not relevant": 0}
            
            for item in st.session_state.historique:
                q_court = item["question"][:50] + "..." if len(item["question"]) > 50 else item["question"]
                
                note = st.radio(
                    f"**{q_court}**",
                    ["💕 Love It!", "😊 It's OK", "💔 Not for me"],
                    horizontal=True,
                    key=f"eval_{hash(item['question'])}"
                )
                
                if "Love" in note:
                    scores["Relevant"] += 1
                elif "OK" in note:
                    scores["Partial"] += 1
                else:
                    scores["Not relevant"] += 1
            
            total = sum(scores.values())
            if total > 0:
                precision = scores["Relevant"] / total
                
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    st.metric("💕 Love Score", f"{precision:.0%}")
                with col_m2:
                    st.metric("💕 Love It", scores["Relevant"])
                with col_m3:
                    st.metric("😊 It's OK", scores["Partial"])
                with col_m4:
                    st.metric("💔 Not Loved", scores["Not relevant"])
                
                # Progress visualization
                fig_data = {
                    "Status": ["Relevant", "Partial", "Not relevant"],
                    "Count": [scores["Relevant"], scores["Partial"], scores["Not relevant"]]
                }
                
                col_chart = st.columns(1)[0]
                with col_chart:
                    st.bar_chart(data=fig_data, x="Status", y="Count", use_container_width=True)


if __name__ == "__main__":
    main()
