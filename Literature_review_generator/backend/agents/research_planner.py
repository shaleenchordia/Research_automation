"""Research Planner Agent"""

import logging
from typing import Dict, List, Any, Optional
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class ResearchPlanner(BaseAgent):
    """Agent responsible for creating research plans"""
    
    def __init__(self, model=None):
        super().__init__(
            name="ResearchPlanner",
            role="Research Planning Specialist",
            model=model
        )
    
    async def execute(self, topic: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Create a research plan based on topic and parameters"""
        
        # Use static queries without LLM to save API quota
        queries = [topic, f"{topic} research", f"{topic} study", f"{topic} analysis", f"{topic} review"]
        
        plan = {
            'topic': topic,
            'search_queries': queries[:5],
            'categories': parameters.get('categories', []),
            'year_range': {
                'start': parameters.get('start_year'),
                'end': parameters.get('end_year')
            },
            'max_results': parameters.get('max_results', 10)
        }
        
        # Update shared memory
        self.update_shared_memory('research_plan', plan)
        
        return {
            'status': 'success',
            'plan': plan
        }
    
    def _extract_queries(self, content: str, topic: str) -> List[str]:
        """Extract search queries from LLM response"""
        # Start with the main topic
        queries = [topic]
        
        # Simple extraction of key phrases (in real scenario, use better NLP)
        lines = content.split('\n')
        for line in lines:
            if line.strip().startswith('-') or line.strip().startswith('•'):
                query = line.strip().lstrip('-•').strip()
                if query and len(query) > 5:
                    queries.append(query)
        
        return queries[:5]  # Return top 5 queries
