import os
from langchain_community.document_loaders import TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

class LibraryRAGEngine:
    def __init__(self, db_path="data/chroma_db"):
        self.db_path = db_path
        # Using a free, local open-source embedding model from HuggingFace
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = None
        
        # Load existing database if it exists
        if os.path.exists(db_path):
            self.vector_store = Chroma(persist_directory=db_path, embedding_function=self.embeddings)

    def ingest_document(self, file_path):
        """
        Reads a library catalog file (TXT or CSV), splits it into searchable chunks,
        and adds it to the Vector Database.
        """
        # 1. Load the file based on its extension
        if file_path.endswith('.csv'):
            loader = CSVLoader(file_path)
        else:
            loader = TextLoader(file_path)
            
        documents = loader.load()
        
        # 2. Split text into manageable snippets (chunks)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)
        
        # 3. Create or update ChromaDB vector store
        if self.vector_store is None:
            self.vector_store = Chroma.from_documents(
                documents=chunks, 
                embedding=self.embeddings, 
                persist_directory=self.db_path
            )
        else:
            self.vector_store.add_documents(chunks)
        
        return f"Successfully ingested {len(chunks)} chunks from {file_path}."

    def retrieve_context(self, query, k=3):
        """
        Searches the database for the top 'k' most relevant catalog details matching the query.
        """
        if self.vector_store is None:
            return "Knowledge base is empty. Please ingest data first."
            
        docs = self.vector_store.similarity_search(query, k=k)
        # Combine the text fragments into a single context string
        context = "\n---\n".join([doc.page_content for doc in docs])
        return context

# Quick test setup
if __name__ == "__main__":
    print("RAG Engine initialized successfully.")