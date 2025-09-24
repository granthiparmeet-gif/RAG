import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()


def load_document(docs_path="docs"):
    """It loads all Text file from Document Folder"""
    print(f"The documents are being loaded from {docs_path}")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} doesnt exits, please create one to start")

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt, *.csv",
        loader_cls=TextLoader,
    )

    documents = loader.load()

    if len(documents)==0:
        raise FileNotFoundError(f"No .txt file found at {docs_path} . Please add your company documents")

    for i, doc in enumerate(documents[:5]):
        print(f"Document {i+1}:")
        print(f"Source : {doc.metadata['source']}")
        print(f"Content length : {len(doc.page_content)} characters")
        print(f"Content preview : {doc.page_content[:100]}")
        print(f"metadata: {doc.metadata}")

    return documents


def spilt_documents(documents, chunk_size=1000, chunk_overlap=0):
    """Split Documents into smaller chunks"""
    print("Splitting Documents into smaller parts")

    text_splitter= CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap= chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:

        for i,chunk in enumerate(chunks[:5]):
            print(f"\n .. Chunk {i+1}")
            print(f"Source : {chunk.metadata['source']}")
            print(f"Length : {len(chunk.page_content)} characters")
            print(f"Content Preview:\n {chunk.page_content}")
            print("-"*50)

        if len(chunks)>5:
            print(f"\n... and {len(chunks) - 5} more chunks")



    
    return chunks



def create_vector_store(chunks, persitent_directory= "db/chorma_db"):
    """Create and persist ChromaDB Vector Store"""
    print("Creating Embeddings and storing in Vector DB")

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    print("Creating a Vector Store")

    vector_store= Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persitent_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    print("Finished creating vector store")

    print(f"Vector store created and saved to {persitent_directory}")
    return vector_store


def main():
    """Main Ingestion Pipeline"""
    print("RAG Document Ingestion Pipeline")

    docs_path="docs"
    persistent_directory= "db/chroma_db"


    if os.path.exists(persistent_directory):
        print("Vector store alreqady exist, No need to process again")

        






    documents = load_document(docs_path="docs")

    chunks = spilt_documents(documents)


if __name__ =="__main__":
    main()
