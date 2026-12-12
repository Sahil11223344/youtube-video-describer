import hashlib
import os
import re
import time

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="YouTube Video Describer", page_icon="🎬")

# ---------- SETTINGS (change these if Google retires a model) ----------
LLM_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "models/gemini-embedding-001"

CHUNK_SIZE = 1500            # bigger chunks = fewer chunks for long videos
CHUNK_OVERLAP = 200
TOKENS_PER_BATCH = 12000     # estimated tokens sent to the embedding model per batch
PAUSE_BETWEEN_BATCHES = 30   # seconds; keeps us under the free 30,000 tokens/minute
MAX_RETRIES = 3              # how many times to retry when Google says "429"

# ---------- API KEY: works on your laptop (.env) and on Streamlit Cloud (secrets) ----------
load_dotenv()


def get_secret(name: str):
    """Look in Streamlit secrets first, then in environment variables / .env."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass  # no secrets file on your laptop
    return os.getenv(name)


_key = get_secret("GOOGLE_API_KEY")
if _key:
    os.environ["GOOGLE_API_KEY"] = _key


class TranscriptError(Exception):
    """Our own error with a friendly message for the user."""


# ---------- STEP 1: DOCUMENT LOADER ----------
def get_video_id(url: str) -> str:
    """Pull the 11-character video id out of any YouTube link."""
    match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    if not match:
        raise TranscriptError("Could not find a video id in this link.")
    return match.group(1)


def download_transcript(url: str, language: str) -> str:
    """Download captions from YouTube and return them as one long string."""
    video_id = get_video_id(url)
    lang_code = "hi" if language == "Hindi" else "en"
    other = "en" if lang_code == "hi" else "hi"

    try:
        proxy_user = get_secret("PROXY_USER")
        proxy_pass = get_secret("PROXY_PASS")
        if proxy_user and proxy_pass:
            # optional: a paid proxy avoids YouTube blocking cloud servers
            from youtube_transcript_api.proxies import WebshareProxyConfig

            api = YouTubeTranscriptApi(
                proxy_config=WebshareProxyConfig(
                    proxy_username=proxy_user, proxy_password=proxy_pass
                )
            )
        else:
            api = YouTubeTranscriptApi()

        transcript = api.fetch(video_id, languages=[lang_code, other])
    except Exception as e:
        name = type(e).__name__
        if name in ("RequestBlocked", "IpBlocked"):
            raise TranscriptError(
                "YouTube is blocking this server's IP address (common on cloud hosting). "
                "Try again later, or run the app on your own computer."
            )
        if name in ("TranscriptsDisabled", "NoTranscriptFound"):
            raise TranscriptError(
                "This video has no captions in English or Hindi, so it cannot be described."
            )
        raise TranscriptError(f"Could not load the transcript ({name}).")

    return " ".join(snippet.text for snippet in transcript)


def get_transcript_text(url: str, language: str) -> str:
    """Download the transcript (and remember it so we don't ask YouTube twice)."""
    cache = st.session_state.setdefault("transcripts", {})
    cache_key = (url.strip(), language)
    if cache_key not in cache:
        cache[cache_key] = download_transcript(url, language)
    return cache[cache_key]


def make_document(text: str) -> list[Document]:
    return [Document(page_content=text, metadata={"source": "youtube"})]


# ---------- STEP 2: TEXT SPLITTER ----------
def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


# ---------- STEP 3: VECTOR DATABASE (safe for long videos) ----------
def estimate_tokens(text: str) -> int:
    # rough and on the safe side; Hindi uses more tokens per character than English
    return len(text) // 2 + 1


def make_batches(chunks: list[Document]) -> list[list[Document]]:
    """Group chunks so each group stays under TOKENS_PER_BATCH."""
    batches, current, tokens = [], [], 0
    for chunk in chunks:
        t = estimate_tokens(chunk.page_content)
        if current and tokens + t > TOKENS_PER_BATCH:
            batches.append(current)
            current, tokens = [], 0
        current.append(chunk)
        tokens += t
    if current:
        batches.append(current)
    return batches


def embed_batch(store, batch, embeddings, note):
    """Embed one batch. If Google says 'too many requests', wait and try again."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            if store is None:
                return FAISS.from_documents(batch, embeddings)
            store.add_documents(batch)
            return store
        except Exception as e:
            msg = str(e)
            is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            if is_rate_limit and attempt < MAX_RETRIES:
                note.info("Hit the free-tier limit. Waiting 60 seconds, then retrying...")
                time.sleep(60)
                note.empty()
            else:
                raise


def build_vector_store(chunks: list[Document]) -> FAISS:
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    batches = make_batches(chunks)

    wait_minutes = round((len(batches) - 1) * PAUSE_BETWEEN_BATCHES / 60, 1)
    st.caption(
        f"{len(chunks)} chunks in {len(batches)} batches. "
        f"Estimated wait: about {wait_minutes} min (free-tier limits)."
    )

    progress = st.progress(0.0, text="Embedding the transcript...")
    note = st.empty()
    store = None

    for i, batch in enumerate(batches, start=1):
        store = embed_batch(store, batch, embeddings, note)
        progress.progress(i / len(batches), text=f"Embedded batch {i}/{len(batches)}")
        if i < len(batches):
            time.sleep(PAUSE_BETWEEN_BATCHES)

    progress.empty()
    return store


# ---------- STEP 4: RETRIEVER + CHAIN ----------
def auto_k(n_chunks: int) -> int:
    """Pick how many chunks to send to Gemini, based on how long the video is."""
    if n_chunks <= 8:
        return n_chunks   # short video: send everything
    if n_chunks <= 20:
        return 8
    if n_chunks <= 50:
        return 10
    return 12             # very long video


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(d.page_content for d in docs)


def build_chain(vector_store: FAISS, language: str, k: int):
    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant that explains YouTube videos.
Answer ONLY using the transcript context below.
If the answer is not in the context, say "I could not find that in the video."
Write your answer in {language}.

Context:
{context}

Question: {question}"""
    ).partial(language=language)

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.2)
    parser = StrOutputParser()

    chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | parser
    )
    return chain


# ---------- STEP 5: STREAMLIT FRONT END ----------
st.title("🎬 YouTube Video Describer")

with st.sidebar:
    language = st.radio("Video / answer language", ["English", "Hindi"])

url = st.text_input("Paste the YouTube link")

question = st.text_input("Your question", value="Describe this video in detail")

if st.button("Go"):
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY not found. Check your .env file or Streamlit secrets.")
    elif not url.strip():
        st.error("Please paste a YouTube link.")
    else:
        try:
            with st.spinner("Getting the transcript..."):
                text = get_transcript_text(url, language)

            # build the vector database only once per video; reuse it for new questions
            video_key = hashlib.md5(text.encode("utf-8")).hexdigest()
            if st.session_state.get("store_key") != video_key:
                chunks = split_documents(make_document(text))
                st.session_state["store"] = build_vector_store(chunks)
                st.session_state["n_chunks"] = len(chunks)
                st.session_state["store_key"] = video_key

            with st.spinner("Thinking..."):
                k = auto_k(st.session_state["n_chunks"])
                chain = build_chain(st.session_state["store"], language, k)
                answer = chain.invoke(question)

            st.subheader("Answer")
            st.write(answer)

        except TranscriptError as e:
            st.error(str(e))
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                st.error(
                    "Gemini free-tier limit reached. Wait about a minute and press Go again. "
                    "Your video is remembered, so it will continue faster."
                )
            else:
                st.error(f"Something went wrong: {e}")