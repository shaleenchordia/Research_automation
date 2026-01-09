"""PDF Reader MCP Client"""

import logging
from typing import Dict, Any
from pathlib import Path
import requests

logger = logging.getLogger(__name__)


class PDFMCPClient:
    """Client for PDF Reader MCP Server"""
    
    def __init__(self, base_url: str = "http://localhost:8001"):
        self.base_url = base_url.rstrip('/')
        self._verify_connection()
    
    def _verify_connection(self):
        """Verify connection to MCP server"""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                pass  # Silent success
            else:
                logger.warning(f"PDF MCP returned status {response.status_code}")
        except Exception as e:
            logger.warning(f"Could not connect to PDF MCP at {self.base_url}")
    
    def read_pdf(self, file_path: str = None, file_content: bytes = None,
                 include_images: bool = False) -> Dict[str, Any]:
        """
        Read PDF and extract text
        
        Args:
            file_path: Path to PDF file
            file_content: PDF file content as bytes
            include_images: Whether to include images in extraction
        
        Returns:
            Dictionary with extracted content and metadata
        """
        try:
            if file_path:
                with open(file_path, 'rb') as f:
                    file_content = f.read()
            elif file_content is None:
                return {"status": "error", "message": "No file provided"}
            
            files = {
                "file": (
                    Path(file_path).name if file_path else "document.pdf",
                    file_content,
                    "application/pdf"
                )
            }
            
            data = {
                "include_images": str(include_images).lower()
            }
            
            response = requests.post(
                f"{self.base_url}/read-pdf",
                files=files,
                data=data,
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            
            # Extract content from response - handle nested structures
            content = None
            
            # Try multiple extraction paths based on MCP response structure
            if isinstance(result, dict):
                # Path 1: result.result.content (standard MCP structure)
                if "result" in result and isinstance(result["result"], dict):
                    content = result["result"].get("content")
                
                # Path 2: result.content (direct content)
                if not content and "content" in result:
                    content = result.get("content")
                
                # Path 3: result.data (alternative structure)
                if not content and "data" in result and isinstance(result["data"], dict):
                    content = result["data"].get("content")
                
                # Path 4: result.results (array structure from MCP)
                if not content and "results" in result and isinstance(result["results"], list):
                    if len(result["results"]) > 0:
                        first_result = result["results"][0]
                        if isinstance(first_result, dict):
                            # Try to get content from first result
                            content = first_result.get("content")
                            if not content and "data" in first_result:
                                content = first_result["data"].get("content")
                            if not content and "text" in first_result:
                                content = first_result.get("text")
            
            # If we still don't have content, use the whole result as fallback
            if not content:
                content = result
            
            return {
                "status": "success",
                "content": content,
                "length": len(str(content)) if content else 0
            }
            
        except requests.exceptions.RequestException as e:
            logger.error(f"PDF reading error: {e}")
            return {"status": "error", "message": str(e)}
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return {"status": "error", "message": str(e)}
    
    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """Extract metadata from PDF"""
        try:
            with open(file_path, 'rb') as f:
                files = {"file": (Path(file_path).name, f, "application/pdf")}
                
                response = requests.post(
                    f"{self.base_url}/extract-metadata",
                    files=files,
                    timeout=10
                )
            
            response.raise_for_status()
            return response.json()
            
        except Exception as e:
            logger.error(f"Error extracting metadata: {e}")
            return {}
