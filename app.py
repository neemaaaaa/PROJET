"""Interface pédagogique. Les algorithmes restent dans rag/ ; ce fichier ne fait que l'affichage."""
import uuid
import streamlit as st
from config import Settings, ROOT
from rag.store import connect
from rag.retrieval import Retriever
from rag.generation import LLM
from rag.rerank import PineconeReranker
from rag.conversation import rag_turn
from rag import tracing

VERSION = "RAG v2"   # étiquette affichée dans le bandeau
EXAMPLES = ["Peut-on nettoyer une plaque texturée avec de l'acétone ?",
            "Comment calibrer la première couche de ma MK3S+ ?",
            "Que s'est-il passé dans l'incident OctoPrint #5201 ?"]
AUTHORITIES = {"Toutes": None, "Constructeur": "manufacturer", "Communauté": "community"}


@st.cache_resource(show_spinner="Chargement du modèle et de l'index…")
def resources(settings):
    """Créé une seule fois par processus, partagé par toutes les sessions."""
    store = connect(settings)
    if not store.exists():
        store.close()
        raise ValueError("Index absent : exécuter python -m rag.ingestion")
    reranker = PineconeReranker(settings.pinecone_key) if settings.pinecone_key else None
    return (Retriever(store, reranker), LLM(settings.groq_key, settings.model),
            LLM(settings.groq_key, settings.router_model))


# --- Page et style --------------------------------------------------------
st.set_page_config(page_title="INPT | Assistant Prusa", page_icon=str(ROOT / "assets" / "inpt_logo.png"),
                   layout="centered")
st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)
st.logo(str(ROOT / "assets" / "inpt_logo.png"), size="large")

# Force la lecture des Secrets Streamlit s'ils existent (en local, .env suffit).
try:
    st.secrets.to_dict()
except FileNotFoundError:
    pass
settings = Settings.load()

try:
    retriever, llm, router_llm = resources(settings)
    n_passages = retriever.store.count()
except Exception as exc:
    # Les ValueError sont nos messages de configuration (sans secret) ; les autres restent génériques.
    detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
    st.error(f"Initialisation impossible : {detail}. Vérifier la configuration et l'index.")
    st.stop()

# Historique propre à chaque onglet du navigateur (session), jamais partagé.
if "turns" not in st.session_state:
    st.session_state.history = []   # ce que voit le LLM (6 derniers messages)
    st.session_state.turns = []     # ce qu'affiche l'interface (tout)
    st.session_state.session_id = uuid.uuid4().hex   # regroupe les traces d'une conversation (Langfuse)

# --- Barre latérale : réglages de recherche --------------------------------
with st.sidebar:
    st.subheader("Recherche")
    mode = st.segmented_control("Méthode", ["hybrid", "dense", "bm25"], default="hybrid",
                                format_func={"hybrid": "Hybride", "dense": "Dense", "bm25": "BM25"}.get)
    top_k = st.slider("Nombre de passages (top-k)", 1, 10, 5)
    source = st.selectbox("Sources", list(AUTHORITIES))

    st.subheader("Qualité")
    use_router = st.toggle("Routeur de questions", value=True,
                           help="Désactivé : comportement V1 (tout message déclenche une recherche).")
    rerank = st.toggle("Reranking", value=retriever.reranker is not None,
                       disabled=retriever.reranker is None,
                       help="20 candidats reclassés par pinecone-rerank-v0, on garde le top-k.")
    st.caption("Les réglages s'appliquent au prochain message.")

    if st.button("Nouvelle conversation", icon=":material/add_comment:", use_container_width=True):
        st.session_state.history, st.session_state.turns = [], []
        st.session_state.session_id = uuid.uuid4().hex
        st.rerun()

    st.divider()
    st.caption(f":material/dns: Mode {settings.mode} · {settings.collection}  \n"
               f":material/database: {n_passages} passages indexés  \n"
               f":material/smart_toy: {settings.model}  \n"
               f":material/visibility: Langfuse {'actif' if tracing.enabled() else 'désactivé'}")

# --- Bandeau ----------------------------------------------------------------
st.markdown(f"""<div class="hero">
  <div class="hero-title">Prusa Knowledge Assistant</div>
  <div class="hero-sub">Master Data &amp; IA · Industrialisation des RAGs</div>
  <div class="hero-tags"><span>{VERSION}</span><span>● {settings.mode.capitalize()}</span>
  <span>{n_passages} passages</span></div>
</div>""", unsafe_allow_html=True)


def show_turn(turn, question, result):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        st.markdown(result["answer"] or "_Réponse vide du modèle. Consulter les diagnostics._")
        hits, cited = result["hits"], result.get("cited", [])
        if result.get("invalid_citations"):
            st.warning(f"Citations sans passage correspondant : {result['invalid_citations']}", icon=":material/warning:")
        if result.get("unsupported"):
            st.warning("Réponse sans citation : à vérifier dans les passages.", icon=":material/warning:")
        # Sources = passages réellement cités (retrouvé ≠ cité) ; lien seulement si l'URL est publique.
        if cited and not result.get("abstained"):
            documents = {}                      # titre → numéros cités : un document = une ligne
            for n in cited:
                documents.setdefault(hits[n - 1]["title"], []).append(n)
            links = []
            for title, numbers in documents.items():
                url = hits[numbers[0] - 1].get("source_url") or ""
                label = "".join(f"[{n}]" for n in numbers) + f" {title}"
                links.append(f"[{label}]({url})" if url.startswith("https://") else label)
            st.caption("**Sources :** " + " · ".join(links))
        footer = [f"route : {result.get('route') or 'question'}"]
        if result.get("diagnostics", {}).get("route_source") == "fallback":
            footer.append(":orange[routeur indisponible → recherche directe]")
        if result.get("trace_url"):
            footer.append(f"[trace Langfuse]({result['trace_url']})")
        st.caption(" · ".join(footer))
        if hits:
            with st.expander(f"Passages retrouvés ({len(hits)}) et diagnostics", icon=":material/search:"):
                st.caption(f"Requête recherchée : *{result['standalone']}*")
                st.json(result["diagnostics"], expanded=True)
                for i, hit in enumerate(hits, 1):
                    with st.container(border=True):
                        badge = " :green-badge[cité]" if i in cited else ""
                        st.markdown(f"**[{i}] {hit['title']}**{badge}")
                        st.caption(f"{hit['doc_id']} · {hit['location']} · {hit['authority']} · score {hit['score']:.4f}")
                        st.text_area("Passage", hit["text"], height=130, disabled=True,
                                     key=f"passage_{turn}_{i}", label_visibility="collapsed")


# --- Conversation -------------------------------------------------------------
for turn, (question, result) in enumerate(st.session_state.turns):
    show_turn(turn, question, result)

question = st.chat_input("Posez votre question sur Prusa ou OctoPrint…", max_chars=1500)

if not st.session_state.turns and not question:
    st.markdown("##### Exemples de questions")
    for example in EXAMPLES:
        if st.button(example, icon=":material/arrow_forward:", use_container_width=True):
            question = example

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche et génération…"), \
                    tracing.conversation(st.session_state.session_id, version=VERSION):
                result = rag_turn(question, st.session_state.history, retriever, llm, top_k,
                                  mode or "hybrid", AUTHORITIES[source], router_llm=router_llm,
                                  use_router=use_router, rerank=rerank)
        except Exception as exc:
            st.error(f"Requête échouée ({type(exc).__name__}). Vérifier les quotas, la connexion et les secrets.")
            st.stop()
    st.session_state.history = result["history"]
    st.session_state.turns.append((question, result))
    st.rerun()
