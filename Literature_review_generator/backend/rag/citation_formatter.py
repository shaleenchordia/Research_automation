"""Citation Formatter - Format citations in various styles"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class CitationFormatter:
    """Format citations in various academic styles"""
    
    @staticmethod
    def format_apa(paper: Dict) -> str:
        """Format citation in APA style"""
        authors = paper.get('authors', [])
        year = paper.get('year', 'n.d.')
        title = paper.get('title', 'Untitled')
        
        # Format authors
        if authors:
            if len(authors) == 1:
                author_str = authors[0]
            elif len(authors) == 2:
                author_str = f"{authors[0]} & {authors[1]}"
            else:
                author_str = f"{authors[0]} et al."
        else:
            author_str = 'Anonymous'
        
        citation = f"{author_str} ({year}). {title}."
        
        # Add DOI if available
        doi = paper.get('doi', '')
        if doi and doi != 'N/A':
            citation += f" https://doi.org/{doi}"
        
        return citation
    
    @staticmethod
    def format_mla(paper: Dict) -> str:
        """Format citation in MLA style"""
        authors = paper.get('authors', [])
        year = paper.get('year', '')
        title = paper.get('title', 'Untitled')
        
        if authors:
            author_str = authors[0]
        else:
            author_str = 'Unknown'
        
        citation = f"{author_str}. \"{title}.\" {year}."
        
        return citation
    
    @staticmethod
    def format_chicago(paper: Dict) -> str:
        """Format citation in Chicago style"""
        authors = paper.get('authors', [])
        year = paper.get('year', '')
        title = paper.get('title', 'Untitled')
        
        if authors:
            author_str = authors[0]
        else:
            author_str = 'Unknown'
        
        citation = f"{author_str}. \"{title}.\" {year}."
        
        return citation
    
    @staticmethod
    def format_bibliography(papers: List[Dict], style: str = 'apa') -> str:
        """Create full bibliography"""
        logger.info(f"Creating {style.upper()} bibliography for {len(papers)} papers")
        
        formatter = {
            'apa': CitationFormatter.format_apa,
            'mla': CitationFormatter.format_mla,
            'chicago': CitationFormatter.format_chicago
        }.get(style, CitationFormatter.format_apa)
        
        citations = []
        for i, paper in enumerate(papers, 1):
            citation = formatter(paper)
            citations.append(f"[{i}] {citation}")
        
        return "\n".join(citations)
    
    @staticmethod
    def create_inline_citation(paper_id: int, style: str = 'numeric') -> str:
        """Create inline citation"""
        if style == 'numeric':
            return f"[{paper_id}]"
        elif style == 'author-year':
            return f"({paper_id})"
        else:
            return f"[{paper_id}]"
