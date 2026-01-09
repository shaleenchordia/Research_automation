"""ArXiv MCP Client"""

import logging
from typing import Dict, List, Optional
import requests

logger = logging.getLogger(__name__)


class ArxivMCPClient:
    """Client for ArXiv MCP Server"""
    
    def __init__(self, base_url: str = "http://localhost:5000"):
        self.base_url = base_url.rstrip('/')
        self._verify_connection()
    
    def _verify_connection(self):
        """Verify connection to MCP server"""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code != 200:
                logger.warning(f"ArXiv MCP returned status {response.status_code}")
        except Exception as e:
            logger.warning(f"Could not connect to ArXiv MCP at {self.base_url}")
    
    def search(self, query: str, max_results: int = 15, 
               categories: Optional[List[str]] = None,
               start_year: Optional[int] = None,
               end_year: Optional[int] = None) -> List[Dict]:
        """
        Search ArXiv for papers
        
        Args:
            query: Search query
            max_results: Maximum number of results
            categories: ArXiv categories to search in
            start_year: Filter papers from this year onwards
            end_year: Filter papers until this year
        
        Returns:
            List of papers with metadata
        """
        try:
            params = {
                'query': query,
                'max_results': max_results,
                'sort_by': 'relevance'
            }
            
            if categories:
                params['categories'] = categories
            
            # Handle date parameters - both must be provided for date filtering to work
            if start_year is not None and end_year is not None:
                try:
                    start_year_int = int(start_year)
                    end_year_int = int(end_year)
                    params['date_from'] = f"{start_year_int}-01-01"
                    params['date_to'] = f"{end_year_int}-12-31"
                except (ValueError, TypeError) as e:
                    logger.warning(f"Invalid year parameters (start: {start_year}, end: {end_year}), skipping date filter. Error: {e}")
            elif start_year is not None or end_year is not None:
                logger.warning(f"Both start_year and end_year must be provided for date filtering. Got start: {start_year}, end: {end_year}")
            
            response = requests.get(
                f"{self.base_url}/search",
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            papers = data.get('papers', []) if isinstance(data, dict) else data
            
            return papers if papers else []
            
        except requests.exceptions.RequestException as e:
            logger.error(f"ArXiv search error: {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error during ArXiv search: {e}")
            return []
    
    def get_paper_details(self, paper_id: str) -> Dict:
        """Get detailed information about a specific paper"""
        try:
            response = requests.get(
                f"{self.base_url}/papers/{paper_id}",
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Error fetching paper details: {e}")
            return {}
    
    def get_citations(self, paper_id: str) -> List[Dict]:
        """Get citations for a paper"""
        try:
            response = requests.get(
                f"{self.base_url}/papers/{paper_id}/citations",
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Error fetching citations: {e}")
            return []
