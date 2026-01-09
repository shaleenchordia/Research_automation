"""Paper Collector Agent"""

import logging
from typing import Dict, List, Any, Optional
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class PaperCollector(BaseAgent):
    """Agent responsible for collecting papers from various sources"""
    
    def __init__(self, model=None, mcp_client=None):
        super().__init__(
            name="PaperCollector",
            role="Paper Collection Specialist",
            model=model
        )
        self.mcp_client = mcp_client
    
    async def execute(self, plan: Dict[str, Any], uploaded_papers: List[str] = None) -> Dict[str, Any]:
        """Collect papers from ArXiv and uploaded sources"""
        all_papers = []
        
        # Phase 1: Search ArXiv via MCP
        if self.mcp_client:
            arxiv_papers = self._search_arxiv(plan)
            all_papers.extend(arxiv_papers)
        
        # Phase 2: Process uploaded papers
        if uploaded_papers:
            uploaded = self._process_uploaded_papers(uploaded_papers)
            all_papers.extend(uploaded)
        
        # Update shared memory
        self.update_shared_memory('collected_papers', all_papers)
        
        # Send to next agent
        self.send_message(
            'PaperAnalyzer',
            'papers_collected',
            {'count': len(all_papers), 'papers': all_papers}
        )
        
        return {
            'status': 'success',
            'papers_count': len(all_papers),
            'papers': all_papers,
            'sources': {
                'arxiv': len([p for p in all_papers if p.get('source') == 'arxiv']),
                'uploaded': len([p for p in all_papers if p.get('source') == 'uploaded'])
            }
        }
    
    def _search_arxiv(self, plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search ArXiv for papers"""
        try:
            papers = []
            papers_per_query = max(1, plan.get('max_results', 15) // len(plan.get('search_queries', [1])))
            
            for query in plan.get('search_queries', []):
                result = self.mcp_client.search(
                    query=query,
                    max_results=papers_per_query,
                    categories=plan.get('categories', []),
                    start_year=plan['year_range'].get('start'),
                    end_year=plan['year_range'].get('end')
                )
                
                # Add source info and extract year from published date
                for paper in result:
                    paper['source'] = 'arxiv'
                    paper['collected_at'] = self.execution_history[-1]['timestamp'] if self.execution_history else ''
                    
                    # Extract year from published date if available
                    if 'published' in paper and paper['published']:
                        try:
                            # published is in ISO format like "2024-01-15T12:34:56+00:00"
                            year_str = paper['published'].split('-')[0]
                            paper['year'] = year_str
                        except (IndexError, AttributeError):
                            paper['year'] = 'N/A'
                    else:
                        paper['year'] = 'N/A'
                
                papers.extend(result)
            
            # Limit to max_results total
            papers = papers[:plan.get('max_results', 15)]
            
            return papers
            
        except Exception as e:
            logger.error(f"Error searching ArXiv: {e}")
            return []
    
    def _process_uploaded_papers(self, uploaded_papers: List[str]) -> List[Dict[str, Any]]:
        """Process user-uploaded PDF papers using MCP as primary method"""
        try:
            papers = []
            
            for file_path in uploaded_papers:
                try:
                    from pathlib import Path
                    pdf_path = Path(file_path)
                    
                    if pdf_path.exists():
                        content = None
                        
                        # PRIMARY: Use MCP to read PDF
                        if self.mcp_client:
                            try:
                                logger.info(f"Reading PDF with MCP: {file_path}")
                                result = self.mcp_client.read_pdf(file_path=file_path)
                                if result and isinstance(result, dict) and result.get('status') == 'success':
                                    content = result.get('content', '')
                                    # Handle case where content might be a list from MCP
                                    if isinstance(content, list):
                                        content = ' '.join([str(item) for item in content])
                                    elif not isinstance(content, str):
                                        content = str(content)
                                    
                                    # If content looks like JSON, try to extract actual text
                                    if content and (content.strip().startswith('{') or content.strip().startswith('[')):
                                        try:
                                            import json
                                            json_data = json.loads(content)
                                            # Try to extract text from JSON structure
                                            extracted_text = self._extract_text_from_json(json_data)
                                            if extracted_text and extracted_text.strip():
                                                content = extracted_text
                                                logger.info(f"Extracted text from JSON response")
                                            else:
                                                # If extraction failed, try to clean up JSON string
                                                content = self._clean_json_string(content)
                                                logger.info(f"Cleaned JSON response")
                                        except json.JSONDecodeError as je:
                                            logger.warning(f"Could not parse JSON from MCP response: {str(je)[:100]}")
                                            # Try to clean up the malformed JSON
                                            content = self._clean_json_string(content)
                                        except Exception as je:
                                            logger.warning(f"Error processing JSON: {str(je)[:100]}")
                                    
                                    logger.info(f"Successfully read PDF with MCP: {file_path}")
                                elif isinstance(result, str):
                                    # MCP returned content directly
                                    content = result
                                    logger.info(f"Successfully read PDF with MCP (direct): {file_path}")
                                elif isinstance(result, list):
                                    # MCP returned list directly
                                    content = ' '.join([str(item) for item in result])
                                    logger.info(f"Successfully read PDF with MCP (list): {file_path}")
                            except Exception as mcp_error:
                                logger.warning(f"MCP read failed for {file_path}: {mcp_error}")
                        
                        # If MCP failed, log warning but don't fallback - MCP should be primary
                        if not content or (isinstance(content, str) and not content.strip()):
                            logger.warning(f"MCP could not read {file_path}, skipping this file")
                            # Still try to delete the file
                            try:
                                pdf_path.unlink()
                                logger.info(f"Deleted unreadable PDF: {file_path}")
                            except Exception as del_error:
                                logger.warning(f"Could not delete {file_path}: {del_error}")
                            continue
                        
                        # Convert content to string if it's not already
                        if isinstance(content, list):
                            content = ' '.join([str(item) for item in content])
                        elif not isinstance(content, str):
                            content = str(content)
                        
                        if content.strip():
                            # Try to extract year from PDF content
                            year = self._extract_year_from_content(content)
                            
                            paper = {
                                'title': f'Uploaded: {pdf_path.stem}',
                                'authors': [],
                                'abstract': content[:500],
                                'year': year,
                                'source': 'uploaded',
                                'file_path': str(file_path),
                                'content': content,
                                'collected_at': self.execution_history[-1]['timestamp'] if self.execution_history else ''
                            }
                            papers.append(paper)
                            
                            # DELETE FILE AFTER SUCCESSFUL READING
                            try:
                                pdf_path.unlink()
                                logger.info(f"Deleted uploaded PDF after processing: {file_path}")
                            except Exception as del_error:
                                logger.warning(f"Could not delete {file_path}: {del_error}")
                        else:
                            logger.warning(f"No content extracted from {file_path}")
                            # Delete empty PDFs too
                            try:
                                pdf_path.unlink()
                                logger.info(f"Deleted empty PDF: {file_path}")
                            except Exception as del_error:
                                logger.warning(f"Could not delete {file_path}: {del_error}")
                    else:
                        logger.warning(f"File not found: {file_path}")
                
                except Exception as file_error:
                    logger.error(f"Error processing file {file_path}: {file_error}")
                    # Try to delete on error too
                    try:
                        from pathlib import Path
                        Path(file_path).unlink()
                        logger.info(f"Deleted PDF after error: {file_path}")
                    except:
                        pass
                    continue
            
            return papers
            
        except Exception as e:
            logger.error(f"Error processing uploaded papers: {e}")
            return []
    
    def _clean_json_string(self, json_str: str) -> str:
        """
        Try to extract readable text from a JSON string that might be malformed
        or wrapped. Uses regex to extract common text patterns.
        """
        try:
            import re
            
            # Try to find text values in JSON-like strings
            # Pattern 1: "text": "..." or 'text': '...'
            pattern1 = r'"text"\s*:\s*["\']([^"\']+)["\']'
            matches = re.findall(pattern1, json_str)
            if matches:
                text = ' '.join(matches)
                if text.strip():
                    return text
            
            # Pattern 2: "content": "..." or similar
            pattern2 = r'"(?:content|body|extracted_text)"\s*:\s*["\']([^"\']+)["\']'
            matches = re.findall(pattern2, json_str)
            if matches:
                text = ' '.join(matches)
                if text.strip():
                    return text
            
            # Pattern 3: Extract any strings longer than 50 characters
            pattern3 = r'["\']([^"\']{50,})["\']'
            matches = re.findall(pattern3, json_str)
            if matches:
                text = ' '.join(matches)
                if text.strip():
                    return text
            
            # Pattern 4: If nothing else works, remove JSON markup and return readable parts
            # Remove quotes, braces, colons, etc.
            cleaned = re.sub(r'[\{\}\[\]\":,]', ' ', json_str)
            # Remove escape sequences
            cleaned = re.sub(r'\\[nrt]', ' ', cleaned)
            # Clean up multiple spaces
            cleaned = re.sub(r'\s+', ' ', cleaned)
            # Remove common JSON field names
            cleaned = re.sub(r'\b(results|data|content|source|success|num_pages|info|type)\b', '', cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r'\s+', ' ', cleaned).strip()
            
            if cleaned and len(cleaned) > 20:
                return cleaned
            
            return None
        
        except Exception as e:
            logger.warning(f"Error cleaning JSON string: {e}")
            return None
    
    def _extract_text_from_json(self, json_data: Any) -> str:
        """
        Extract actual text content from JSON structure returned by MCP
        Recursively searches for text content in nested JSON with multiple strategies
        """
        try:
            text_parts = []
            
            # If it's a dict, look for text-like fields
            if isinstance(json_data, dict):
                # Primary content fields in PDF MCP responses (in priority order)
                primary_fields = ['content', 'text', 'extracted_text', 'body', 'pages']
                
                # Try primary fields first
                for field in primary_fields:
                    if field in json_data:
                        value = json_data[field]
                        if isinstance(value, str) and value.strip() and len(value) > 20:
                            text_parts.append(value)
                            break  # Found good content, stop looking
                
                # If no primary field found, look for any string values that look like content
                if not text_parts:
                    for key, value in json_data.items():
                        if isinstance(value, str) and len(value) > 100:
                            # Skip metadata keys
                            if key.lower() not in ['source', 'path', 'filename', 'format', 'version']:
                                text_parts.append(value)
                
                # Look in results array if present and we don't have content yet
                if not text_parts and 'results' in json_data and isinstance(json_data['results'], list):
                    for result in json_data['results']:
                        if isinstance(result, dict):
                            # Recursively extract from each result
                            extracted = self._extract_text_from_json(result)
                            if extracted:
                                text_parts.append(extracted)
                                break  # Found content, stop
                
                # Also check 'data' field recursively
                if not text_parts and 'data' in json_data:
                    extracted = self._extract_text_from_json(json_data['data'])
                    if extracted:
                        text_parts.append(extracted)
            
            # If it's a list, extract from each item
            elif isinstance(json_data, list):
                for item in json_data:
                    extracted = self._extract_text_from_json(item)
                    if extracted:
                        text_parts.append(extracted)
                        break  # Found content, stop
            
            # If it's a string, return it if substantial
            elif isinstance(json_data, str) and json_data.strip() and len(json_data) > 20:
                return json_data.strip()
            
            # Join all text parts
            if text_parts:
                combined = '\n'.join(text_parts)
                if combined.strip():
                    return combined
            
            return None
        
        except Exception as e:
            logger.warning(f"Error extracting text from JSON: {e}")
            return None
    
    def _extract_year_from_content(self, content: str) -> str:
        """Try to extract year from PDF content"""
        import re
        
        # Look for common year patterns in PDF text
        # Check for patterns like "2023", "2024", etc. typically in first 1000 characters
        try:
            first_part = content[:2000]
            
            # Look for years in common patterns
            year_patterns = [
                r'\b(20\d{2})\b',  # Years like 2023, 2024
                r'©\s*(20\d{2})',  # Copyright years
                r'\(\s*(20\d{2})\s*\)',  # Years in parentheses
            ]
            
            for pattern in year_patterns:
                matches = re.findall(pattern, first_part)
                if matches:
                    # Return the first match (most likely to be publication year)
                    return matches[0]
            
            return 'N/A'
        except Exception:
            return 'N/A'
