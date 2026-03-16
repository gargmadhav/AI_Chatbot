import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class RAGLogic:
    def __init__(self, data_path, model_name='all-MiniLM-L6-v2'):
        """
        Initializes the RAG components.
        :param data_path: Path to the JSON data file.
        :param model_name: Name of the sentence-transformer model to use.
        """
        self.data_path = data_path
        self.model = SentenceTransformer(model_name)
        self.raw_data = []
        self.documents = []
        self.index = None
        
    def load_data(self):
        """
        Loads the JSON data and prepares it for embedding.
        Uses dynamic field discovery to avoid hardcoding.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
            
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
        
        # Ensure raw_data is a list
        if isinstance(self.raw_data, dict):
            self.raw_data = [self.raw_data]
            
        self.documents = []
        for item in self.raw_data:
            # Dynamically extract all keys and values to build a descriptive string
            # This avoids hardcoding specific fields like 'name' or 'price'
            text_parts = []
            for key, value in item.items():
                if value is not None:
                    # Format as Key: Value for clear semantic meaning
                    text_parts.append(f"{key}: {value}")
            
            # Join all metadata into a single searchable document
            document_text = ". ".join(text_parts)
            self.documents.append(document_text)
            
    def build_index(self):
        """
        Creates embeddings for the documents and builds a FAISS index.
        """
        if not self.documents:
            self.load_data()
        
        print(f"Creating embeddings for {len(self.documents)} items...")
        embeddings = self.model.encode(self.documents, show_progress_bar=True)
        
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(embeddings).astype('float32'))
        print("FAISS index built successfully.")
        
    def retrieve(self, query, k=3):
        """
        Searches the index for the top K most relevant items.
        :param query: The user's search query.
        :param k: Number of results to retrieve.
        :return: A list of strings containing the retrieved product info.
        """
        if self.index is None:
            self.build_index()
            
        query_vector = self.model.encode([query])
        distances, indices = self.index.search(np.array(query_vector).astype('float32'), k)
        
        results = []
        for i in indices[0]:
            if i != -1 and i < len(self.raw_data):
                results.append(self.raw_data[i])
        
        return results

if __name__ == "__main__":
    # Quick test if run directly
    rag = RAGLogic("products_100_unique_xlsx_file.json")
    rag.load_data()
    rag.build_index()
    results = rag.retrieve("Tell me about MacBook")
    print("\nTop Results:")
    for res in results:
        print("-", res)
