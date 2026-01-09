"""
backend.py - FastAPI Backend Server
"""
import os
import json
import logging
import re
from pathlib import Path
from typing import List, Optional
from datetime import datetime
import asyncio

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

from agents import AgentCoordinator
from mcp_clients import MCPOrchestrator
from rag import RAGCitationTracker
from utils import DocumentGenerator, TextProcessor

# Setup logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Suppress verbose logging from libraries
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)
logging.getLogger("uvicorn.access").setLevel(logging.ERROR)
logging.getLogger("uvicorn").setLevel(logging.WARNING)

# Initialize FastAPI
app = FastAPI(
    title="Literature Review Generator with AI Agents",
    description="Advanced literature review generation using AI agents, RAG, and MCP",
    version="2.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom middleware for user-friendly logging
@app.middleware("http")
async def log_requests(request, call_next):
    """Log HTTP requests in user-friendly format"""
    import time
    start_time = time.time()
    
    response = await call_next(request)
    
    duration = time.time() - start_time
    
    # Only log important endpoints
    if "/api/" in request.url.path:
        status_msg = "OK" if response.status_code == 200 else "FAIL"
        method = request.method
        path = request.url.path
        
        if "generate-review" in path:
            logger.warning(f"[{status_msg}] Literature review generation - {duration:.1f}s")
        elif "upload-papers" in path:
            logger.warning(f"[{status_msg}] Papers uploaded - {duration:.2f}s")
        elif "revise-section" in path:
            logger.warning(f"[{status_msg}] Section revised - {duration:.1f}s")
    
    return response

# Global state
coordinator = None
mcp_orchestrator = None
rag_tracker = None

# Create directories
UPLOAD_DIR = Path("uploads")
RESULTS_DIR = Path("results")
VECTOR_DB_DIR = Path("vector_db")
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)


# Pydantic Models
class ReviewRequest(BaseModel):
    topic: str
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    categories: Optional[List[str]] = None


class RevisionRequest(BaseModel):
    section_text: str
    revision_request: str


class DownloadRequest(BaseModel):
    format: str  # 'pdf' or 'docx'
    result: Optional[dict] = None  # Optional result data from frontend


# API Routes
@app.on_event("startup")
async def startup_event():
    """Initialize coordinator on startup"""
    global coordinator, mcp_orchestrator, rag_tracker
    
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment")
    
    # Initialize Google Generative AI
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.0-flash')
    
    # Initialize MCP orchestrator
    mcp_orchestrator = MCPOrchestrator(
        arxiv_url=os.getenv('ARXIV_MCP_URL', 'http://localhost:8000'),
        pdf_url=os.getenv('PDF_MCP_URL', 'http://localhost:8001')
    )
    
    # Initialize RAG tracker
    rag_tracker = RAGCitationTracker(
        model_name="intfloat/e5-base-v2"
    )
    
    # Initialize agent coordinator
    coordinator = AgentCoordinator(
        model=model,
        mcp_client=mcp_orchestrator,
        rag_tracker=rag_tracker
    )


@app.get("/")
async def root():
    return {"message": "Literature Review Generator API", "status": "running"}


@app.post("/api/generate-review")
async def generate_review(request: ReviewRequest):
    """Generate literature review with all agents and RAG"""
    try:
        # Validate year parameters
        if request.start_year is not None and request.end_year is not None:
            if request.start_year > request.end_year:
                raise HTTPException(status_code=400, detail="start_year must be less than or equal to end_year")
        
        # Validate year is reasonable (1900-2100)
        for year in [request.start_year, request.end_year]:
            if year is not None and (year < 1900 or year > 2100):
                raise HTTPException(status_code=400, detail=f"Year {year} is out of valid range (1900-2100)")
        
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Prepare parameters (fixed max_results to 15 to comply with free API quota)
        params = {
            'max_results': 15,
            'start_year': request.start_year,
            'end_year': request.end_year,
            'categories': request.categories
        }
        
        # Get uploaded papers if any
        uploaded_papers = []
        uploads_path = UPLOAD_DIR
        if uploads_path.exists():
            uploaded_papers = [str(f) for f in uploads_path.glob('*.pdf')]
        
        # Execute full orchestration
        result = await coordinator.orchestrate_review_generation(
            topic=request.topic,
            parameters=params,
            uploaded_papers=uploaded_papers if uploaded_papers else None
        )
        
        if result['status'] != 'success':
            raise HTTPException(status_code=500, detail=result.get('message'))
        
        # Save results
        result_file = RESULTS_DIR / f"{session_id}_result.json"
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)
        
        return {
            "status": "success",
            "session_id": session_id,
            "result": result
        }
        
    except Exception as e:
        logger.error(f"Error generating review: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload-papers")
async def upload_papers(files: List[UploadFile] = File(...)):
    """Upload PDF papers"""
    try:
        uploaded_files = []
        
        for file in files:
            if not file.filename.endswith('.pdf'):
                continue
            
            file_path = UPLOAD_DIR / file.filename
            
            with open(file_path, 'wb') as f:
                content = await file.read()
                f.write(content)
            
            uploaded_files.append(str(file_path))
        
        return {
            "status": "success",
            "files_uploaded": len(uploaded_files),
            "files": uploaded_files
        }
    except Exception as e:
        logger.error(f"Error uploading files: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/revise-section")
async def revise_section(request: RevisionRequest):
    """Revise a specific section"""
    try:
        revised_text = await coordinator.revise_section(
            request.section_text,
            request.revision_request
        )
        
        return {
            "status": "success",
            "revised_text": revised_text
        }
    except Exception as e:
        logger.error(f"Error revising section: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/download")
async def download_document(request: DownloadRequest):
    """Download document in PDF or DOCX format"""
    try:
        # Helper function to remove citations from text
        def remove_citations(text: str) -> str:
            """Remove citation markers like [1], [2,3], [U] from text"""
            # Remove citation markers: [1], [1,2], [1, 2, 3], [U], etc.
            text = re.sub(r'\[[U\d,\s]+\]', '', text)
            # Clean up multiple spaces
            text = re.sub(r'\s+', ' ', text)
            return text.strip()
        
        # Get result data - either from request or from latest file
        result_data = None
        document_data = None
        
        if request.result:
            # Use result from request (sent by frontend)
            result_data = request.result
            document_data = result_data.get('document', {})
        else:
            # Try to get from latest result file
            result_files = sorted(RESULTS_DIR.glob('*_result.json'))
            if result_files:
                latest_result_file = result_files[-1]
                with open(latest_result_file, 'r') as f:
                    file_result = json.load(f)
                result_data = file_result.get('result', {})
                document_data = result_data.get('document', {})
        
        if not document_data:
            logger.error("No document data available. Request has result: {}, files exist: {}".format(
                request.result is not None, 
                len(list(RESULTS_DIR.glob('*_result.json'))) > 0
            ))
            raise HTTPException(status_code=404, detail="No document available")
        
        # Get sections
        sections = document_data.get('sections', {})
        if not sections:
            raise HTTPException(status_code=404, detail="No sections in document")
        
        # Combine all sections into single document text and remove citations
        # Sort sections by key to maintain order
        section_list = []
        for key in sorted(sections.keys()):
            section = sections[key]
            title = section.get('title', '')
            content = section.get('content', '')
            # Remove citations from content
            content_clean = remove_citations(content)
            if title and content_clean:
                section_list.append(f"{title}\n\n{content_clean}")
        
        document_text = "\n\n".join(section_list)
        
        if not document_text.strip():
            raise HTTPException(status_code=404, detail="Document has no content")
        
        topic = document_data.get('topic', 'literature_review')
        
        # Get papers for bibliography
        papers = document_data.get('papers', [])
        
        filename = topic.replace(' ', '_').replace('/', '_')
        
        try:
            if request.format == 'pdf':
                file_path = RESULTS_DIR / f"{filename}.pdf"
                try:
                    DocumentGenerator.generate_pdf(document_text, topic, str(file_path), papers)
                    
                    if not file_path.exists() or file_path.stat().st_size == 0:
                        logger.warning(f"PDF generation resulted in empty file, falling back to DOCX")
                        raise Exception("PDF is empty")
                    
                    return FileResponse(
                        path=str(file_path),
                        filename=f"{filename}.pdf",
                        media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{filename}.pdf"'}
                    )
                except Exception as pdf_error:
                    logger.warning(f"PDF generation failed: {pdf_error}, falling back to DOCX")
                    # Fallback to DOCX
                    file_path = RESULTS_DIR / f"{filename}.docx"
                    DocumentGenerator.generate_docx(document_text, topic, str(file_path), papers)
                    
                    if not file_path.exists() or file_path.stat().st_size == 0:
                        raise HTTPException(status_code=500, detail="Document generation failed for both PDF and DOCX")
                    
                    return FileResponse(
                        path=str(file_path),
                        filename=f"{filename}.docx",
                        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        headers={"Content-Disposition": f'attachment; filename="{filename}.docx"'}
                    )
                
            elif request.format == 'docx':
                file_path = RESULTS_DIR / f"{filename}.docx"
                DocumentGenerator.generate_docx(document_text, topic, str(file_path), papers)
                
                if not file_path.exists() or file_path.stat().st_size == 0:
                    raise HTTPException(status_code=500, detail="DOCX generation failed")
                
                return FileResponse(
                    path=str(file_path),
                    filename=f"{filename}.docx",
                    media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f'attachment; filename="{filename}.docx"'}
                )
            
            else:
                raise HTTPException(status_code=400, detail="Invalid format. Use 'pdf' or 'docx'")
        
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error generating document: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Document generation failed: {str(e)}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in download endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/citation-map")
async def get_citation_map():
    """Get citation mapping"""
    try:
        citation_map = coordinator.shared_memory.get('citation_map', {})
        return {"status": "success", "citation_map": citation_map}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/agent-status")
async def get_agent_status():
    """Get status of all agents"""
    try:
        status = coordinator.get_agent_status()
        return {"status": "success", "agents": status}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
