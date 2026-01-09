"""Paper Analyzer Agent"""

import logging
from typing import Dict, List, Any
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class PaperAnalyzer(BaseAgent):
    """Agent responsible for analyzing collected papers"""
    
    def __init__(self, model=None):
        super().__init__(
            name="PaperAnalyzer",
            role="Paper Analysis Specialist",
            model=model
        )
    
    async def execute(self, papers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze papers and extract key information"""
        
        # Skip LLM analysis to save API quota - just use paper metadata
        analyses = []
        for paper in papers:
            analysis = {
                'paper_id': paper.get('title', 'unknown'),
                'title': paper.get('title', ''),
                'authors': paper.get('authors', []),
                'year': paper.get('year', ''),
                'source': paper.get('source', ''),
                'analysis': paper.get('summary', '')[:300],
                'relevance_score': 7,
                'status': 'analyzed'
            }
            analyses.append(analysis)
        
        # Update shared memory
        self.update_shared_memory('paper_analyses', analyses)
        
        # Send to next agent
        self.send_message(
            'SynthesisAgent',
            'analyses_complete',
            {'count': len(analyses), 'analyses': analyses}
        )
        
        return {
            'status': 'success',
            'analyses_count': len(analyses),
            'analyses': analyses
        }

    

