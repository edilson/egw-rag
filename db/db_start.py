import glob
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from docling.document_converter import DocumentConverter
from itertools import chain
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import GPT4AllEmbeddings

load_dotenv()

BASE_FOLDER="source_documents"
COLLECTION_NAME="doc_index"
VERBOSE=False

async def retrieve_documents():
    documents = await load_documents()

    chunks = chunk_documents(documents)

    db = Chroma.from_documents(
        documents=chunks,
        embedding=GPT4AllEmbeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=os.getenv("CHROMA_PERSIST_DIR")
    )

    return db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 10}
    )

async def load_documents():
    loader = PyPDFDirectoryLoader(
        mode="page",
        glob="*.pdf",
        path=BASE_FOLDER,
        extract_images=False,
        extraction_mode="layout"
    )

    return await loader.aload()

def chunk_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", "? ", "! "],
        chunk_size=1200,
        chunk_overlap=300
    )

    return text_splitter.split_documents(docs)