"""Revision Agent - Handles user revisions"""

import logging
from typing import Dict, Any
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class RevisionAgent(BaseAgent):
    """Agent responsible for revising specific sections based on user feedback"""
    
    def __init__(self, model=None):
        super().__init__(
            name="RevisionAgent",
            role="Content Revision Specialist",
            model=model
        )
    
    async def execute(self, section_text: str, revision_request: str, 
                      context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Revise a specific section based on user request"""
        
        revised_text = await self._revise_section(section_text, revision_request, context)
        
        # Update shared memory
        self.update_shared_memory('last_revision', {
            'original': section_text,
            'revision_request': revision_request,
            'revised': revised_text
        })
        
        return {
            'status': 'success',
            'revised_text': revised_text,
            'revision_request': revision_request
        }
    
    async def _revise_section(self, section_text: str, revision_request: str, 
                             context: Dict[str, Any] = None) -> str:
        """Revise a single section"""
        
        # Simple revision prompt
        prompt = f"""Revise this text based on the user's request:

REQUEST: {revision_request}

TEXT:
{section_text}

Provide only the revised text."""
        
        revised = self.think(prompt)
        
        # If revision fails, return original with note
        if not revised or len(revised) < 20:
            revised = section_text
        
        return revised
