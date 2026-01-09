"""Vector Store - Manages embeddings and similarity search"""

import logging
import json
from typing import Dict, List, Tuple, Any
from pathlib import Path
import numpy as np

from sentence_transformers import SentenceTransformer
import faiss

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages vector embeddings and similarity search"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize vector store"""
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []  # List of (doc_id, text, metadata)
    
    def add_document(self, doc_id: str, text: str, metadata: Dict = None):
        """Add a single document to the vector store"""
        embedding = self.model.encode([text])[0]
        self.index.add(np.array([embedding]).astype('float32'))
        
        self.documents.append({
            'id': doc_id,
            'text': text,
            'metadata': metadata or {},
            'embedding_idx': len(self.documents)
        })
        
        logger.info(f"Added document: {doc_id}")
    
    def add_documents_batch(self, documents: List[Tuple[str, str, Dict]]):
        """Add multiple documents efficiently"""
        if not documents:
            return
        
        logger.info(f"Adding {len(documents)} documents to vector store...")
        
        texts = [doc[1] for doc in documents]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        self.index.add(np.array(embeddings).astype('float32'))
        
        for doc_id, text, metadata in documents:
            self.documents.append({
                'id': doc_id,
                'text': text,
                'metadata': metadata or {},
                'embedding_idx': len(self.documents) - 1
            })
        
        logger.info(f"Batch add complete")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search similar documents"""
        if len(self.documents) == 0:
            logger.warning("Vector store is empty")
            return []
        
        query_embedding = self.model.encode([query])[0]
        distances, indices = self.index.search(
            np.array([query_embedding]).astype('float32'),
            min(top_k, len(self.documents))
        )
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            doc = self.documents[int(idx)]
            results.append({
                'id': doc['id'],
                'text': doc['text'],
                'metadata': doc['metadata'],
                'score': float(1 / (1 + distance))  # Convert distance to similarity
            })
        
        return results
    
    def get_document(self, doc_id: str) -> Dict:
        """Get a specific document by ID"""
        for doc in self.documents:
            if doc['id'] == doc_id:
                return doc
        return None
    
    def save(self, path: str):
        """Save vector store to disk"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self.index, f"{path}/index.faiss")
        
        with open(f"{path}/documents.json", 'w') as f:
            json.dump(self.documents, f, indent=2)
        
        logger.info(f"Vector store saved to {path}")
    
    def load(self, path: str):
        """Load vector store from disk"""
        self.index = faiss.read_index(f"{path}/index.faiss")
        
        with open(f"{path}/documents.json", 'r') as f:
            self.documents = json.load(f)
        
        logger.info(f"Vector store loaded from {path}")
