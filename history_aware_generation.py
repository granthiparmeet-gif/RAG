from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_chroma import Chroma


load_dotenv()

persistent_directory = "db/chromadb"
embeddings = OpenAIEmbeddings(model= "text-embedding-3-small")
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embeddings
)


model = ChatOpenAI(model = "gpt-40-mini")

chat_history = []

def ask_question(user_question):
    print(f"\nYou asked {user_question}")

    if chat_history:
        messages = [
            SystemMessage(content= "Given the search history, rewrite the new question to be standalone and searchable. Just return the rewritten question")
        ]+ chat_history+[
            HumanMessage(content=f"New question : {user_question}")
        ]

        result = model.invoke(messages)
        search_question = result.content.strip()
        print(f"Searching for : {search_question}")

    else:
        search_question=user_question


    retriever = db.as_retriever(search_kwargs = {"k":3})
    docs= retriever.invoke(search_question)

    print(f"Found {len(docs)} relavant documents")

