"""MCP Orchestrator - Coordinates all MCP servers"""

import logging
from typing import Dict, List, Any, Optional

from .arxiv_mcp_client import ArxivMCPClient
from .pdf_mcp_client import PDFMCPClient

logger = logging.getLogger(__name__)


class MCPOrchestrator:
    """Orchestrates interactions with all MCP servers"""
    
    def __init__(self, arxiv_url: str = "http://localhost:8000",
                 pdf_url: str = "http://localhost:8001"):
        """Initialize MCP orchestrator"""
        
        self.arxiv_client = ArxivMCPClient(arxiv_url)
        self.pdf_client = PDFMCPClient(pdf_url)
    
    def search(self, query: str, max_results: int = 15,
               categories: Optional[List[str]] = None,
               start_year: Optional[int] = None,
               end_year: Optional[int] = None) -> List[Dict]:
        """Search ArXiv"""
        return self.arxiv_client.search(
            query=query,
            max_results=max_results,
            categories=categories,
            start_year=start_year,
            end_year=end_year
        )
    
    def search_arxiv(self, query: str, max_results: int = 15,
                    categories: Optional[List[str]] = None,
                    start_year: Optional[int] = None,
                    end_year: Optional[int] = None) -> List[Dict]:
        """Search ArXiv (alias for search)"""
        return self.search(
            query=query,
            max_results=max_results,
            categories=categories,
            start_year=start_year,
            end_year=end_year
        )
    
    def read_pdf(self, file_path: str = None,
                file_content: bytes = None) -> Dict[str, Any]:
        """Read PDF file"""
        return self.pdf_client.read_pdf(
            file_path=file_path,
            file_content=file_content
        )
    
    def process_uploaded_papers(self, file_paths: List[str]) -> List[Dict]:
        """Process uploaded PDF files"""
        results = []
        
        for file_path in file_paths:
            result = self.read_pdf(file_path=file_path)
            
            if result.get('status') == 'success':
                results.append({
                    'file_path': file_path,
                    'content': result.get('content', ''),
                    'status': 'success'
                })
            else:
                results.append({
                    'file_path': file_path,
                    'status': 'error',
                    'error': result.get('message', 'Unknown error')
                })
        
        return results
    
    def get_status(self) -> Dict[str, Any]:
        """Get status of all MCP servers"""
        return {
            'arxiv': 'ready',  # Would check actual status
            'pdf': 'ready'
        }
