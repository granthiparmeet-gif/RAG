from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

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


combined_input = f"""Based on the following Documents please answer the following questions: {query}

Documents:
{"\n".join([f"- {doc.page_content}" for doc in relavant_docs])}
Please provide a clear and helpful answer , based only on the provided information from these documents. If you cant find the answer in the documents, Say 'I dont have enough information to answer the question.'

"""

model = ChatOpenAI(model="gpt-4o-mini")

messages = [
    SystemMessage(content = "You are a helpful assistant, If you dont know the answer just say I dont know"),
    HumanMessage(content=combined_input)

]

result = model.invoke(messages)

print ("\n Genrated Response --")
print("Content only")
print(result.content)