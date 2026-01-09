"""RAG Citation Tracker - Core RAG functionality with FAISS and HuggingFace embeddings"""

import logging
import json
import re
import random
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import numpy as np

from sentence_transformers import SentenceTransformer
import faiss

logger = logging.getLogger(__name__)


class RAGCitationTracker:
    """RAG-based citation tracking with HuggingFace embeddings and FAISS"""
    
    def __init__(self, model_name: str = "intfloat/e5-base-v2"):
        """Initialize RAG tracker with better academic embeddings"""
        
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device='cpu')
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        # FAISS index
        self.index = faiss.IndexFlatL2(self.dimension)
        self.paper_chunks = []  # Store chunks with metadata
        self.papers = []  # Store paper metadata
    
    def add_papers(self, papers: List[Dict], paper_contents: List[str] = None):
        """Add papers to RAG system with numbering"""
        
        # Number papers: user-uploaded papers get [U], others get [1,2,3...]
        user_paper_count = 0
        arxiv_paper_count = 1
        
        for idx, paper in enumerate(papers):
            source = paper.get('source', 'unknown')
            
            # Assign citation number based on source
            if source == 'uploaded':
                user_paper_count += 1
                citation_num = f"U{user_paper_count}" if user_paper_count > 1 else "U"
            else:
                citation_num = str(arxiv_paper_count)
                arxiv_paper_count += 1
            
            self.papers.append({
                'id': idx,
                'citation_num': citation_num,  # NEW: Store citation number
                'title': paper.get('title', ''),
                'authors': paper.get('authors', []),
                'year': paper.get('year', ''),
                'abstract': paper.get('abstract', '')[:500],
                'source': source,
                'is_user_paper': source == 'uploaded'  # NEW: Flag for user papers
            })
            
            # Get paper content
            if paper_contents and idx < len(paper_contents):
                content = paper_contents[idx]
            else:
                content = f"{paper.get('title', '')}. {paper.get('abstract', '')}"
            
            # Ensure content is a string (handle cases where it might be a list)
            if isinstance(content, list):
                content = ' '.join([str(item) for item in content])
            else:
                content = str(content)
            
            # Chunk the content
            chunks = self._chunk_text(content, chunk_size=512, overlap=50)
            
            for chunk_idx, chunk in enumerate(chunks):
                self.paper_chunks.append({
                    'paper_id': idx,
                    'chunk_id': chunk_idx,
                    'text': chunk,
                    'paper_title': paper.get('title', '')
                })
            
            # ADD SPECIAL CHUNK: Title + Abstract combined
            # This is extremely reliable for academic citations
            abstract = paper.get('abstract', '')
            if isinstance(abstract, list):
                abstract = ' '.join([str(item) for item in abstract])
            else:
                abstract = str(abstract)
            
            title_abstract = f"{paper.get('title', '')}. {abstract}"
            if title_abstract.strip():
                self.paper_chunks.append({
                    'paper_id': idx,
                    'chunk_id': -1,  # Special ID for title+abstract
                    'text': title_abstract,
                    'paper_title': paper.get('title', ''),
                    'is_title_abstract': True  # Mark as special chunk
                })
        
        # Create embeddings
        if self.paper_chunks:
            texts = [chunk['text'] for chunk in self.paper_chunks]
            embeddings = self.model.encode(texts, show_progress_bar=False)
            self.index.add(np.array(embeddings).astype('float32'))
    
    def _chunk_text(self, text: str, chunk_size: int = 256, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks optimized for semantic matching"""
        # Ensure text is a string
        if isinstance(text, list):
            text = ' '.join([str(item) for item in text])
        elif not isinstance(text, str):
            text = str(text)
        
        # Handle empty text
        if not text.strip():
            return []
        
        # Split by sentences first for better semantic chunks
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Word count of current sentence
            sentence_length = len(sentence.split())
            
            # If adding this sentence exceeds chunk size, save current chunk
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # Keep overlap - start new chunk with last sentence
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # Add last chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        # Filter out very short chunks
        chunks = [c for c in chunks if len(c.split()) >= 5]
        return chunks if chunks else [text]
    
    def find_citations(self, text: str, top_k: int = 10, threshold: float = 0.40, weak_threshold: float = 0.33) -> List[Tuple[str, List[int]]]:
        """
        Find citations for sentences using SOFT relevance rule
        Rule: Only cite if similarity > (0.80 * best_score)
        
        Args:
            text: Text to find citations for
            top_k: Number of top results to check
            threshold: Strong citation threshold (0.40)
            weak_threshold: Weak citation threshold (0.33)
        
        Returns: List of (sentence, [paper_ids])
        """
        sentences = self._split_sentences(text)
        cited_sentences = []
        
        for sentence in sentences:
            if len(sentence.split()) < 5:  # Skip very short sentences
                continue
            
            # Get embedding
            query_embedding = self.model.encode([sentence])
            
            # Search FAISS index
            distances, indices = self.index.search(
                np.array(query_embedding).astype('float32'), 
                min(top_k, len(self.paper_chunks))
            )
            
            # Convert L2 distances to similarity scores
            similarities = 1 / (1 + distances[0])
            
            # Get best match score
            best_score = similarities[0] if len(similarities) > 0 else 0
            
            # Soft rule: cite if score > (0.80 * best_score)
            soft_threshold = 0.80 * best_score
            
            # Get papers - NO forced citations
            cited_papers = set()
            for idx, sim in zip(indices[0], similarities):
                if idx < len(self.paper_chunks):
                    # Apply soft relevance rule
                    if sim > soft_threshold and sim > weak_threshold:  # Must meet both conditions
                        paper_id = self.paper_chunks[idx]['paper_id']
                        cited_papers.add(paper_id)
            
            if cited_papers:
                cited_sentences.append((sentence, sorted(list(cited_papers))))
        
        return cited_sentences
    
    def annotate_text_with_citations(self, text: str, format: str = 'numeric', threshold: float = 0.40, weak_threshold: float = 0.33) -> Dict[str, Any]:
        """
        Annotate each sentence with citations using STRICT relevance rule
        Rule: Only cite if similarity > (0.90 * best_score) AND score > 0.50 weak_threshold
        
        This gives selective, high-quality citations - only the best matches.
        
        Returns: {'text': annotated_text, 'citations': {citation_num: paper_info}, 'sentence_citations': {sentence: [citation_nums]}}
        """
        sentences = self._split_sentences(text)
        annotated_sentences = []
        citation_map = {}
        sentence_citations = {}
        cited_paper_ids = set()
        
        # Build citation map for all papers
        for paper in self.papers:
            cit_num = paper['citation_num']
            if cit_num not in citation_map:
                citation_map[cit_num] = paper
        
        for sentence in sentences:
            if not sentence.strip():
                annotated_sentences.append(sentence)
                continue
            
            # Skip very short sentences (less than 5 words)
            if len(sentence.split()) < 5:
                annotated_sentences.append(sentence)
                continue
            
            # Find citations for this sentence - using STRICT relevance
            citation_nums = []
            
            if self.index.ntotal > 0:  # Only if we have chunks
                try:
                    # Get embedding for sentence
                    query_embedding = self.model.encode([sentence])
                    
                    # Search FAISS index - search broadly
                    k = min(15, len(self.paper_chunks))  # Check top 15
                    distances, indices = self.index.search(
                        np.array(query_embedding).astype('float32'),
                        k
                    )
                    
                    # Convert L2 distances to similarity scores
                    similarities = 1 / (1 + distances[0])
                    
                    # Get best match score for strict rule
                    best_score = similarities[0] if len(similarities) > 0 else 0
                    # STRICT: 90% of best score (was 80%), and weak threshold increased to 0.50
                    soft_threshold_val = 0.90 * best_score
                    strict_weak_threshold = 0.50
                    
                    # Get papers that meet STRICT relevance rule
                    cited_papers = {}  # paper_id -> max_similarity
                    for idx, sim in zip(indices[0], similarities):
                        # Apply strict relevance rule AND high minimum threshold
                        if sim > soft_threshold_val and sim > strict_weak_threshold and idx < len(self.paper_chunks):
                            paper_id = self.paper_chunks[idx]['paper_id']
                            # Keep track of max similarity for this paper
                            if paper_id not in cited_papers:
                                cited_papers[paper_id] = sim
                            else:
                                cited_papers[paper_id] = max(cited_papers[paper_id], sim)
                    
                    # Sort by similarity and limit to top 5 papers
                    sorted_papers = sorted(cited_papers.items(), key=lambda x: x[1], reverse=True)[:5]
                    
                    # Randomly select 1-3 citations from the top papers (reduced from 1-5)
                    if len(sorted_papers) > 0:
                        max_cites = min(3, len(sorted_papers))  # Max 3 citations per sentence
                        num_cites = random.randint(1, max_cites) if len(sorted_papers) > 0 else 0
                        selected_papers = sorted_papers[:num_cites]
                        
                        for pid, sim in selected_papers:
                            if pid < len(self.papers):
                                cit_num = self.papers[pid]['citation_num']
                                if cit_num not in citation_nums:
                                    citation_nums.append(cit_num)
                                    cited_paper_ids.add(pid)
                except Exception as e:
                    # If embedding fails, skip
                    pass
            
            # Add citation to sentence if found
            if citation_nums:
                # Sort citations for consistency
                citation_str = f" [{','.join(sorted(citation_nums))}]"
                annotated_sentence = sentence.rstrip() + citation_str
                sentence_citations[sentence] = sorted(citation_nums)
            else:
                annotated_sentence = sentence
            
            annotated_sentences.append(annotated_sentence)
        
        annotated_text = ' '.join(annotated_sentences)
        
        return {
            'text': annotated_text,
            'citations': citation_map,
            'sentence_citations': sentence_citations,
            'cited_paper_ids': cited_paper_ids
        }
    
    def _format_author_year_citations(self, paper_ids: List[int]) -> str:
        """Format citations as (Author Year)"""
        citations = []
        for pid in paper_ids:
            if pid < len(self.papers):
                paper = self.papers[pid]
                authors = paper.get('authors', [])
                year = paper.get('year', 'n.d.')
                
                if authors:
                    author = authors[0].split()[-1]  # Last name
                else:
                    author = 'Unknown'
                
                citations.append(f"{author} {year}")
        
        return f"({'; '.join(citations)})"
    
    def get_citation_map(self, text: str) -> Dict[str, Any]:
        """Get detailed citation mapping"""
        citations = self.find_citations(text)
        
        citation_map = {
            'total_citations': sum(len(papers) for _, papers in citations),
            'cited_sentences': len(citations),
            'cited_papers_set': set(),
            'details': []
        }
        
        for sentence, paper_ids in citations:
            paper_details = []
            for pid in paper_ids:
                if pid < len(self.papers):
                    paper = self.papers[pid]
                    citation_map['cited_papers_set'].add(pid)
                    
                    paper_details.append({
                        'id': pid + 1,
                        'title': paper.get('title', ''),
                        'authors': paper.get('authors', []),
                        'year': paper.get('year', ''),
                        'source': paper.get('source', '')
                    })
            
            citation_map['details'].append({
                'sentence': sentence[:150] + '...' if len(sentence) > 150 else sentence,
                'papers': paper_details,
                'paper_ids': [pid + 1 for pid in paper_ids]
            })
        
        # Convert set to list for JSON serialization
        citation_map['cited_papers_set'] = list(citation_map['cited_papers_set'])
        
        return citation_map
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Better sentence splitting with regex
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip() and len(s.split()) > 2]
    
    def save_index(self, path: str):
        """Save FAISS index and metadata"""
        logger.info(f"Saving RAG index to {path}...")
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{path}/index.faiss")
        
        # Save metadata
        with open(f"{path}/metadata.json", 'w') as f:
            json.dump({
                'papers': self.papers,
                'model_name': self.model_name,
                'dimension': self.dimension
            }, f, indent=2)
        
        logger.info(f"RAG index saved successfully")
    
    def load_index(self, path: str):
        """Load FAISS index and metadata"""
        logger.info(f"Loading RAG index from {path}...")
        
        self.index = faiss.read_index(f"{path}/index.faiss")
        
        with open(f"{path}/metadata.json", 'r') as f:
            data = json.load(f)
            self.papers = data['papers']
        
        logger.info(f"RAG index loaded successfully")
