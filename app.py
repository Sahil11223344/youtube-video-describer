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

# If Google retires a model, change these two names
LLM_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "models/gemini-embedding-001"

BATCH_SIZE = 10        # chunks embedded at a time (keeps us under the free limit)
PAUSE_SECONDS = 30     # wait between batches

# API key: from .env on your laptop, or from Streamlit secrets when hosted
load_dotenv()
try:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass


# ---------- STEP 1: DOCUMENT LOADER ----------
def get_video_id(url):
    match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    if not match:
        raise ValueError("Could not find a video id in this link.")
    return match.group(1)


def load_document(video_id, language):
    lang_code = "hi" if language == "Hindi" else "en"
    other = "en" if lang_code == "hi" else "hi"
    transcript = YouTubeTranscriptApi().fetch(video_id, languages=[lang_code, other])
    text = " ".join(snippet.text for snippet in transcript)
    return [Document(page_content=text)]


# ---------- STEP 2: TEXT SPLITTER ----------
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    return splitter.split_documents(docs)


# ---------- STEP 3: VECTOR DATABASE ----------
def build_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    store = None
    progress = st.progress(0.0, text="Building the database...")

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]

        for attempt in range(3):  # retry if Google says "too many requests"
            try:
                if store is None:
                    store = FAISS.from_documents(batch, embeddings)
                else:
                    store.add_documents(batch)
                break
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    st.info("Free limit reached. Waiting 60 seconds...")
                    time.sleep(60)
                else:
                    raise

        done = min(i + BATCH_SIZE, len(chunks))
        progress.progress(done / len(chunks), text=f"Embedded {done}/{len(chunks)} chunks")
        if done < len(chunks):
            time.sleep(PAUSE_SECONDS)

    progress.empty()
    return store


# ---------- STEP 4: RETRIEVER + CHAIN ----------
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def build_chain(store, language, k):
    retriever = store.as_retriever(search_kwargs={"k": k})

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

    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


# ---------- STEP 5: STREAMLIT FRONT END ----------
st.title("🎬 YouTube Video Describer")

language = st.sidebar.radio("Video / answer language", ["English", "Hindi"])
url = st.text_input("Paste the YouTube link")
question = st.text_input("Your question", value="Describe this video in detail")

if st.button("Go"):
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY not found. Check your .env file or Streamlit secrets.")
    elif not url.strip():
        st.error("Please paste a YouTube link.")
    else:
        try:
            video_id = get_video_id(url)
            key = f"{video_id}-{language}"

            # build the database once per video, then reuse it for more questions
            if st.session_state.get("key") != key:
                with st.spinner("Loading transcript..."):
                    chunks = split_documents(load_document(video_id, language))
                st.session_state["store"] = build_vector_store(chunks)
                st.session_state["n_chunks"] = len(chunks)
                st.session_state["key"] = key

            k = min(st.session_state["n_chunks"], 10)  # more chunks for longer videos

            with st.spinner("Thinking..."):
                chain = build_chain(st.session_state["store"], language, k)
                answer = chain.invoke(question)

            st.subheader("Answer")
            st.write(answer)

        except Exception as e:
            st.error(f"Something went wrong: {e}")