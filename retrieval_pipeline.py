from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

persistent_directory = "db/chroma_db"
embedding_model= OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"} 
)

query="How much did Microsoft pay to acquire Github"

retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k":5,
        "score_threshold":0.3
        })

relavant_docs = retriever.invoke(query)

print(f"User Query : {query}\n")

print("--Context--")

for i,doc in enumerate(relavant_docs):
    print(f"Document {i+1}\n {doc.page_content}\n")