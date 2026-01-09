"""Text Processor - Text processing utilities"""

import logging
import re
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class TextProcessor:
    """Text processing utilities"""
    
    @staticmethod
    def split_into_sections(text: str) -> Dict[str, str]:
        """Split text into sections based on headers"""
        sections = {}
        current_section = "Introduction"
        current_content = []
        
        for line in text.split('\n'):
            if line.startswith('#'):
                if current_content:
                    sections[current_section] = '\n'.join(current_content)
                
                current_section = line.lstrip('#').strip()
                current_content = []
            else:
                current_content.append(line)
        
        if current_content:
            sections[current_section] = '\n'.join(current_content)
        
        return sections
    
    @staticmethod
    def extract_sentences(text: str) -> List[str]:
        """Extract sentences from text"""
        # More sophisticated sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip() and len(s.split()) > 2]
    
    @staticmethod
    def remove_citations_format(text: str) -> str:
        """Remove citation markers from text"""
        # Remove [1,2,3] style citations
        text = re.sub(r'\[\d+(?:,\d+)*\]', '', text)
        return text
    
    @staticmethod
    def find_section_boundaries(text: str) -> Dict[str, Tuple[int, int]]:
        """Find start and end positions of sections"""
        boundaries = {}
        
        for match in re.finditer(r'^#+\s+(.+)$', text, re.MULTILINE):
            section_name = match.group(1)
            start = match.start()
            boundaries[section_name] = (start, start + len(match.group(0)))
        
        return boundaries
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters
        text = re.sub(r'[^\w\s.,;:!?()\[\]-]', '', text)
        return text.strip()
    
    @staticmethod
    def extract_keywords(text: str, num_keywords: int = 10) -> List[str]:
        """Extract keywords from text"""
        # Simple keyword extraction based on word frequency
        words = text.lower().split()
        
        # Filter out common words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'is', 'was', 'are', 'be', 'been', 'being'
        }
        
        word_freq = {}
        for word in words:
            word = re.sub(r'[^\w]', '', word)
            if word and len(word) > 3 and word not in stop_words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_words[:num_keywords]]
    
    @staticmethod
    def calculate_text_statistics(text: str) -> Dict:
        """Calculate text statistics"""
        words = text.split()
        sentences = TextProcessor.extract_sentences(text)
        characters = len(text)
        
        return {
            'words': len(words),
            'sentences': len(sentences),
            'characters': characters,
            'avg_sentence_length': len(words) / len(sentences) if sentences else 0,
            'paragraphs': len(text.split('\n\n'))
        }
