import os
import re
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass  # no secrets file locally, so the .env key is used instead

# If you get a "model not found" error, change these names to the current free Gemini models
LLM_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "models/gemini-embedding-001"


# ---------- STEP 1: DOCUMENT LOADER ----------
def get_video_id(url: str) -> str:
    """Pull the 11-character video id out of any YouTube link."""
    match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    if not match:
        raise ValueError("Could not find a video id in this link.")
    return match.group(1)


def load_document(url: str, language: str) -> list[Document]:
    """Download the transcript of the video and wrap it in a LangChain Document."""
    video_id = get_video_id(url)
    lang_code = "hi" if language == "Hindi" else "en"
    other = "en" if lang_code == "hi" else "hi"

    # try the chosen language first, then the other one
    transcript = YouTubeTranscriptApi().fetch(video_id, languages=[lang_code, other])
    text = " ".join(snippet.text for snippet in transcript)
    return [Document(page_content=text, metadata={"video_id": video_id})]


# ---------- STEP 2: TEXT SPLITTER ----------
def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(docs)


# ---------- STEP 3: VECTOR DATABASE ----------
def build_vector_store(chunks: list[Document]) -> FAISS:
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    return FAISS.from_documents(chunks, embeddings)


# ---------- STEP 4: RETRIEVER + CHAIN ----------
def format_docs(docs: list[Document]) -> str:
    """Join the retrieved chunks into one block of text."""
    return "\n\n".join(d.page_content for d in docs)


def build_chain(vector_store: FAISS, language: str):
    # retriever: finds the 4 chunks most similar to the question
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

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

    # the chain:
    #   question -> retriever -> context text
    #   question -> passed through unchanged
    #   both go into prompt -> llm -> parser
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
st.set_page_config(page_title="YouTube Video Describer", page_icon="🎬")
st.title("🎬 YouTube Video Describer")

with st.sidebar:
    language = st.radio("Video / answer language", ["English", "Hindi"])

url = st.text_input("Paste the YouTube link")
question = st.text_input("Your question", value="Describe this video in detail")

if st.button("Go"):
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY not found. Check your .env file.")
    elif not url:
        st.error("Please paste a YouTube link.")
    else:
        try:
            with st.spinner("Loading transcript and building the database..."):
                docs = load_document(url, language)
                chunks = split_documents(docs)
                vector_store = build_vector_store(chunks)

            with st.spinner("Thinking..."):
                chain = build_chain(vector_store, language)
                answer = chain.invoke(question)

            st.subheader("Answer")
            st.write(answer)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
