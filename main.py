import json
import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

def initialize_rag(data_file="hotels.json"):
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file '{data_file}' not found")

    try:
        # Load JSON data
        with open(data_file, "r", encoding="utf-8") as f:
            hotels_data = json.load(f)
        
        # Convert hotel JSONs to text documents
        documents = []
        for hotel in hotels_data:
            hotel_text = json.dumps(hotel, indent=2)
            documents.append(hotel_text)
        
        # Split documents (optional)
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.create_documents(documents)

        # Create vector store
        embeddings = OllamaEmbeddings(model="llama3.1")
        vectorstore = Chroma.from_documents(texts, embeddings)

        # Set up LLM
        llm = Ollama(model="llama3.1", temperature=0.7)
        # Create QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm,
            retriever=vectorstore.as_retriever(),
            chain_type_kwargs={
                "prompt": PromptTemplate.from_template(
                    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
                )
            }
        )

        return qa_chain

    except Exception as e:
        print(f"Initialization failed: {str(e)}")
        return None


def ask_question(qa_chain, question):
    try:
        result = qa_chain({"query": question})
        return result["result"]
    except Exception as e:
        return f"Error processing question: {str(e)}"


if __name__ == "__main__":
    print("Initializing RAG system with hotel data...")
    qa = initialize_rag()

    if qa:
        print("System ready. Type 'quit' to exit.")
        while True:
            query = input("\nYour question: ").strip()
            if query.lower() == 'quit':
                break
            if query:
                answer = ask_question(qa, query)
                print(f"\nAnswer: {answer}")
    else:
        print("Failed to initialize RAG system. Please check the error above.")


        # Load data → Split → Embed → Store in Chroma → Build QA chain → User asks → Retrieve context → LLM generates answer.
