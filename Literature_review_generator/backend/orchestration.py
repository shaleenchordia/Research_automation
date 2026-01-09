"""
orchestration.py - Agent-to-Agent Communication with LangChain
"""
import os
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import asyncio

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool as LangChainTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.memory import ConversationBufferMemory
from langchain_core.agents import AgentAction, AgentFinish


from google import genai
from google.genai.types import GenerateContentConfig

from tools import MCPClient, RAGCitationTracker, CitationFormatter, DocumentProcessor

logger = logging.getLogger(__name__)


class AgentCoordinator:
    """Coordinates multiple agents using LangChain A2A"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = genai.Client(api_key=api_key)
        
        # Initialize tools
        self.mcp_client = MCPClient()
        self.rag_tracker = RAGCitationTracker()
        self.citation_formatter = CitationFormatter()
        self.doc_processor = DocumentProcessor(self.mcp_client)
        
        # LangChain setup
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=api_key,
            temperature=0.3
        )
        
        # Agent memory (shared across all agents)
        self.shared_memory = {}
        
        logger.info("Agent Coordinator initialized with LangChain A2A")
    
    def _create_langchain_tools(self) -> List[LangChainTool]:
        """Create LangChain tools for agents"""
        return [
            LangChainTool(
                name="search_papers",
                func=self._search_papers_tool,
                description="Search for academic papers on ArXiv. Input: query string. Returns: list of papers."
            ),
            LangChainTool(
                name="read_pdf",
                func=self._read_pdf_tool,
                description="Read and extract text from PDF. Input: file path. Returns: extracted text."
            ),
            LangChainTool(
                name="store_memory",
                func=self._store_memory_tool,
                description="Store information in shared memory. Input: 'key:value'. Returns: confirmation."
            ),
            LangChainTool(
                name="retrieve_memory",
                func=self._retrieve_memory_tool,
                description="Retrieve information from shared memory. Input: key. Returns: stored value."
            )
        ]
    
    def _search_papers_tool(self, query: str) -> str:
        """Tool: Search papers"""
        try:
            params = self.shared_memory.get('search_params', {})
            papers = self.mcp_client.search_arxiv(
                query=query,
                max_results=params.get('max_results', 10),
                start_year=params.get('start_year'),
                end_year=params.get('end_year')
            )
            self.shared_memory['last_search_results'] = papers
            return f"Found {len(papers)} papers. Stored in memory as 'last_search_results'."
        except Exception as e:
            return f"Error searching papers: {e}"
    
    def _read_pdf_tool(self, file_path: str) -> str:
        """Tool: Read PDF"""
        try:
            result = self.doc_processor.process_uploaded_pdf(file_path)
            if result.get('status') == 'success':
                content = result['content'][:1000]  # First 1000 chars
                return f"PDF read successfully. Content preview: {content}"
            return f"Error: {result.get('error', 'Unknown error')}"
        except Exception as e:
            return f"Error reading PDF: {e}"
    
    def _store_memory_tool(self, input_str: str) -> str:
        """Tool: Store in memory"""
        try:
            key, value = input_str.split(':', 1)
            self.shared_memory[key.strip()] = value.strip()
            return f"Stored '{key}' in shared memory."
        except Exception as e:
            return f"Error storing memory: {e}"
    
    def _retrieve_memory_tool(self, key: str) -> str:
        """Tool: Retrieve from memory"""
        value = self.shared_memory.get(key.strip())
        if value:
            return str(value)
        return f"No value found for key '{key}'"
    
    async def create_research_plan(self, topic: str, params: Dict) -> Dict[str, Any]:
        """Agent 1: Research Planning with A2A"""
        logger.info("=== Agent 1: Research Planning ===")
        
        # Store parameters
        self.shared_memory['topic'] = topic
        self.shared_memory['search_params'] = params
        
        prompt = f"""You are a Research Strategy Planner. Create a focused research plan for: "{topic}"

        Generate:
        1. 3-5 search queries (2-4 words each)
        2. Key themes to explore
        3. Paper selection criteria
        
        Use the store_memory tool to save the plan as 'research_plan:your_plan'
        
        Be concise and actionable."""
        
        response = self.llm.invoke(prompt)
        
        # Parse response
        plan = {
            'topic': topic,
            'search_queries': self._extract_queries(response.content),
            'timestamp': datetime.now().isoformat(),
            'raw_response': response.content
        }
        
        self.shared_memory['research_plan'] = plan
        logger.info(f"Research plan created with {len(plan['search_queries'])} queries")
        
        return plan
    
    def _extract_queries(self, text: str) -> List[str]:
        """Extract search queries from agent response"""
        import re
        # Look for quoted strings or numbered lists
        queries = re.findall(r'"([^"]+)"', text)
        if not queries:
            queries = re.findall(r'\d+\.\s+([^\n]+)', text)
        if not queries:
            topic = self.shared_memory.get('topic', '')
            queries = [topic, f"{topic} methods", f"{topic} applications"]
        return queries[:5]
    
    async def search_and_collect_papers(self, uploaded_files: List[str] = None) -> List[Dict]:
        """Agent 2: Paper Collection with A2A"""
        logger.info("=== Agent 2: Paper Collection ===")
        
        plan = self.shared_memory.get('research_plan', {})
        queries = plan.get('search_queries', [self.shared_memory.get('topic', '')])
        params = self.shared_memory.get('search_params', {})
        
        all_papers = []
        
        # Search ArXiv for each query
        for query in queries:
            papers = self.mcp_client.search_arxiv(
                query=query,
                max_results=params.get('max_results', 10),
                start_year=params.get('start_year'),
                end_year=params.get('end_year')
            )
            all_papers.extend(papers)
        
        # Remove duplicates by title
        seen_titles = set()
        unique_papers = []
        for paper in all_papers:
            title = paper.get('title', '').lower()
            if title not in seen_titles:
                seen_titles.add(title)
                unique_papers.append(paper)
        
        # Add uploaded papers
        if uploaded_files:
            for file_path in uploaded_files:
                result = self.doc_processor.process_uploaded_pdf(file_path)
                if result.get('status') == 'success':
                    unique_papers.append({
                        'title': result['metadata'].get('title', 'Uploaded Paper'),
                        'authors': result['metadata'].get('authors', []),
                        'year': result['metadata'].get('year', 'N/A'),
                        'content': result['content'],
                        'source': 'uploaded',
                        'file_path': file_path
                    })
        
        self.shared_memory['collected_papers'] = unique_papers
        logger.info(f"Collected {len(unique_papers)} unique papers")
        
        return unique_papers
    
    async def analyze_papers_parallel(self, papers: List[Dict]) -> List[Dict]:
        """Agent 3: Parallel Paper Analysis with A2A"""
        logger.info("=== Agent 3: Paper Analysis (Parallel) ===")
        
        # Split papers into batches
        batch_size = 5
        batches = [papers[i:i+batch_size] for i in range(0, len(papers), batch_size)]
        
        # Analyze in parallel
        tasks = [self._analyze_batch(i, batch) for i, batch in enumerate(batches)]
        results = await asyncio.gather(*tasks)
        
        # Flatten results
        all_analyses = []
        for batch_results in results:
            all_analyses.extend(batch_results)
        
        self.shared_memory['paper_analyses'] = all_analyses
        logger.info(f"Analyzed {len(all_analyses)} papers")
        
        return all_analyses
    
    async def _analyze_batch(self, batch_id: int, papers: List[Dict]) -> List[Dict]:
        """Analyze a batch of papers"""
        analyses = []
        
        for i, paper in enumerate(papers):
            prompt = f"""Analyze this research paper:

            Title: {paper.get('title', 'N/A')}
            Authors: {', '.join(paper.get('authors', [])[:3])}
            Year: {paper.get('year', 'N/A')}
            Abstract: {paper.get('abstract', 'N/A')[:500]}

            Provide:
            - Research focus (2 sentences)
            - Key findings (3-4 points)
            - Methodology
            - Significance

            Keep it under 150 words."""
            
            config = GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=500
            )
            
            response = self.client.models.generate_content(
                model='gemini-2.0-flash',
                contents=prompt,
                config=config
            )
            
            analyses.append({
                'paper_id': i,
                'title': paper.get('title'),
                'analysis': response.text,
                'metadata': {
                    'authors': paper.get('authors', []),
                    'year': paper.get('year'),
                    'source': paper.get('source', 'arxiv')
                }
            })
        
        logger.info(f"Batch {batch_id}: Analyzed {len(analyses)} papers")
        return analyses
    
    async def synthesize_literature(self) -> str:
        """Agent 4: Literature Synthesis with RAG Citations"""
        logger.info("=== Agent 4: Literature Synthesis ===")
        
        papers = self.shared_memory.get('collected_papers', [])
        analyses = self.shared_memory.get('paper_analyses', [])
        topic = self.shared_memory.get('topic', '')
        
        # Add papers to RAG system
        paper_contents = []
        for paper in papers:
            content = f"{paper.get('title', '')}. {paper.get('abstract', '')} {paper.get('content', '')}"
            paper_contents.append(content)
        
        self.rag_tracker.add_papers(papers, paper_contents)
        
        # Create synthesis
        analyses_text = "\n\n".join([
            f"Paper: {a['title']}\n{a['analysis']}"
            for a in analyses
        ])
        
        prompt = f"""Create a comprehensive literature review on: {topic}

        Based on {len(analyses)} papers, synthesize:
        
        1. Overview (100 words)
        2. Common Methodologies (150 words)
        3. Key Findings (200 words)
        4. Trends and Patterns (150 words)
        5. Research Gaps (100 words)
        
        Paper Analyses:
        {analyses_text}
        
        Write in academic style, be analytical."""
        
        config = GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=2000
        )
        
        response = self.client.models.generate_content(
            model='gemini-2.0-flash',
            contents=prompt,
            config=config
        )
        
        synthesis_text = response.text
        
        # Add RAG citations
        annotated_synthesis = self.rag_tracker.annotate_text_with_citations(synthesis_text)
        citation_map = self.rag_tracker.get_citation_map(synthesis_text)
        
        self.shared_memory['synthesis'] = annotated_synthesis
        self.shared_memory['citation_map'] = citation_map
        
        logger.info(f"Synthesis created with {citation_map['total_citations']} citations")
        
        return annotated_synthesis
    
    async def format_final_document(self) -> Dict[str, Any]:
        """Agent 5: Final Formatting"""
        logger.info("=== Agent 5: Final Formatting ===")
        
        topic = self.shared_memory.get('topic', '')
        synthesis = self.shared_memory.get('synthesis', '')
        papers = self.shared_memory.get('collected_papers', [])
        citation_map = self.shared_memory.get('citation_map', {})
        
        # Create bibliography
        bibliography = self.citation_formatter.format_bibliography(papers)
        
        # Format final document
        document = f"""# Literature Review: {topic}

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}
**Total Papers:** {len(papers)}
**Citations:** {citation_map.get('total_citations', 0)}

---

## Abstract

This literature review synthesizes findings from {len(papers)} recent papers on {topic}. The review identifies key methodologies, trends, and research gaps in the field.

---

## Main Content

{synthesis}

---

## References

{bibliography}

---

## Citation Details

Total cited sentences: {citation_map.get('cited_sentences', 0)}

"""
        
        result = {
            'document': document,
            'synthesis': synthesis,
            'bibliography': bibliography,
            'citation_map': citation_map,
            'papers': papers,
            'topic': topic
        }
        
        self.shared_memory['final_document'] = result
        logger.info("Final document formatted")
        
        return result
    
    async def revise_section(self, section_text: str, revision_request: str) -> str:
        """Revise a specific section based on user feedback"""
        logger.info("=== Revision Request ===")
        
        prompt = f"""Revise this section based on the following request:

        ORIGINAL SECTION:
        {section_text}

        REVISION REQUEST:
        {revision_request}

        Provide the revised section maintaining academic tone and citations."""
        
        response = self.llm.invoke(prompt)
        revised_text = response.content
        
        # Re-annotate with citations
        revised_with_citations = self.rag_tracker.annotate_text_with_citations(revised_text)
        
        logger.info("Section revised")
        return revised_with_citations