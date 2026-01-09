"""Agent Coordinator - Orchestrates A2A communication"""

import logging
import asyncio
from typing import Dict, List, Any, Optional
from pathlib import Path
import json

from .research_planner import ResearchPlanner
from .paper_collector import PaperCollector
from .paper_analyzer import PaperAnalyzer
from .synthesis_agent import SynthesisAgent
from .revision_agent import RevisionAgent

logger = logging.getLogger(__name__)


class AgentCoordinator:
    """Coordinates all agents and their communication"""
    
    def __init__(self, model=None, mcp_client=None, rag_tracker=None):
        self.model = model
        self.mcp_client = mcp_client
        self.rag_tracker = rag_tracker
        
        # Initialize agents
        self.research_planner = ResearchPlanner(model=model)
        self.paper_collector = PaperCollector(model=model, mcp_client=mcp_client)
        self.paper_analyzer = PaperAnalyzer(model=model)
        self.synthesis_agent = SynthesisAgent(model=model, rag_tracker=rag_tracker)
        self.revision_agent = RevisionAgent(model=model)
        
        # Setup shared memory
        self.shared_memory = {}
        self._setup_shared_memory()
        
        # Message flow log
        self.message_log = []
    
    def _setup_shared_memory(self):
        """Setup shared memory for all agents"""
        agents = [
            self.research_planner,
            self.paper_collector,
            self.paper_analyzer,
            self.synthesis_agent,
            self.revision_agent
        ]
        
        for agent in agents:
            agent.shared_memory = self.shared_memory
            
            # Register event handlers
            agent.register_callback('memory_updated', self._on_memory_updated)
    
    def _on_memory_updated(self, data: Dict):
        """Handle memory updates"""
        pass
    
    async def orchestrate_review_generation(self, topic: str, parameters: Dict[str, Any],
                                            uploaded_papers: List[str] = None) -> Dict[str, Any]:
        """Orchestrate the full literature review generation process"""
        
        try:
            # Phase 1: Research Planning
            plan_result = await self.research_planner.execute(topic, parameters)
            if plan_result['status'] != 'success':
                raise Exception("Research planning failed")
            
            plan = plan_result['plan']
            
            # Phase 2: Paper Collection
            collection_result = await self.paper_collector.execute(plan, uploaded_papers)
            if collection_result['status'] != 'success':
                raise Exception("Paper collection failed")
            
            papers = collection_result['papers']
            
            if not papers:
                return {
                    'status': 'error',
                    'message': 'No papers found for the given topic'
                }
            
            # Phase 3: Paper Analysis
            analysis_result = await self.paper_analyzer.execute(papers)
            if analysis_result['status'] != 'success':
                raise Exception("Paper analysis failed")
            
            analyses = analysis_result['analyses']
            
            # Phase 4: Literature Synthesis with RAG
            synthesis_result = await self.synthesis_agent.execute(papers, analyses, topic)
            if synthesis_result['status'] != 'success':
                raise Exception("Synthesis failed")
            
            # Build final document including sections
            final_document = {
                'topic': topic,
                'sections': synthesis_result['sections'],
                'citation_map': synthesis_result['citation_map'],
                'papers_used': len(papers),
                'papers': papers,
                'sources': collection_result.get('sources', {}),
                'metadata': {
                    'plan': plan,
                    'analyses_count': len(analyses),
                    'total_papers': len(papers)
                }
            }
            
            # Update shared memory
            self.shared_memory['final_document'] = final_document
            
            # Calculate total section content length
            total_length = sum(len(section.get('content', '')) for section in final_document['sections'].values())
            
            return {
                'status': 'success',
                'document': final_document,
                'summary': {
                    'papers_collected': len(papers),
                    'papers_analyzed': len(analyses),
                    'sections_generated': len(final_document['sections']),
                    'citations_found': synthesis_result['citation_map'].get('total_citations', 0),
                    'document_length': total_length
                }
            }
            
        except Exception as e:
            logger.error(f"Error in orchestration: {e}", exc_info=True)
            return {
                'status': 'error',
                'message': str(e)
            }
    
    async def revise_section(self, section_text: str, revision_request: str) -> str:
        """Revise a specific section"""
        result = await self.revision_agent.execute(
            section_text,
            revision_request,
            context=self.shared_memory.get('final_document', {})
        )
        return result.get('revised_text', section_text)
    
    def get_agent_status(self) -> Dict[str, Any]:
        """Get status of all agents"""
        agents = [
            self.research_planner,
            self.paper_collector,
            self.paper_analyzer,
            self.synthesis_agent,
            self.revision_agent
        ]
        
        return {
            'agents': [agent.get_execution_summary() for agent in agents],
            'shared_memory_keys': list(self.shared_memory.keys())
        }
    
    def save_state(self, path: str):
        """Save orchestrator state to file"""
        state = {
            'shared_memory': self.shared_memory,
            'agent_status': self.get_agent_status()
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(state, f, indent=2, default=str)
