"""Document Generator - Generate PDF and DOCX"""

import logging
import re
from pathlib import Path
from html import escape

from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

logger = logging.getLogger(__name__)


class DocumentGenerator:
    """Generate PDF and DOCX documents with robust character handling"""
    
    @staticmethod
    def _escape_para(text: str) -> str:
        """
        Comprehensive escape function for ReportLab text
        Handles: HTML entities, control chars, emojis, unicode, markdown, special symbols
        """
        if not text:
            return ""
        
        try:
            # Step 1: Use html.escape for &, <, > (proper XML escaping)
            text = escape(text)
            
            # Step 2: Remove ASCII control characters (except space, newline, tab)
            text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", " ", text)
            
            # Step 3: Remove problematic Unicode characters
            # Keep common characters, replace others with space
            safe_chars = []
            for c in text:
                # Keep ASCII printable, common accented chars, and basic symbols
                code = ord(c)
                if code < 0x10000:  # Basic Multilingual Plane
                    safe_chars.append(c)
                else:  # Emojis and rare unicode
                    safe_chars.append(" ")
            text = "".join(safe_chars)
            
            # Step 4: Convert bracket characters (can confuse XML parsing)
            # Don't convert brackets in citations, only in text content
            text = text.replace("{", "(").replace("}", ")")
            
            # Step 5: Remove markdown formatting
            text = text.replace("**", "").replace("__", "")
            text = text.replace("~~", "").replace("__", "")
            
            # Step 6: Clean up multiple spaces
            text = re.sub(r"\s+", " ", text)
            
            return text.strip()
        
        except Exception as e:
            logger.warning(f"Error escaping text: {e}, returning original text")
            return str(text)[:500]  # Fallback: truncate and return
    
    @staticmethod
    def _split_paragraph(text: str, max_length: int = 800) -> list:
        """
        Split large paragraphs into smaller chunks to prevent ReportLab crashes
        Tries to break at sentence boundaries for readability
        """
        if len(text) <= max_length:
            return [text]
        
        chunks = []
        current_chunk = ""
        
        # Try to split at sentence boundaries first
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        for sentence in sentences:
            # If single sentence is too long, split it
            if len(sentence) > max_length:
                # Split at word boundaries
                words = sentence.split()
                temp = ""
                for word in words:
                    if len(temp) + len(word) + 1 > max_length:
                        if temp:
                            chunks.append(temp)
                        temp = word
                    else:
                        temp += " " + word if temp else word
                if temp:
                    current_chunk += " " + temp if current_chunk else temp
            else:
                # Add sentence to current chunk
                if len(current_chunk) + len(sentence) + 1 > max_length:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = sentence
                else:
                    current_chunk += " " + sentence if current_chunk else sentence
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks if chunks else [text]
    
    @staticmethod
    def generate_pdf(content: str, title: str, output_path: str, papers: list = None):
        """Generate PDF document with citations and bibliography - SAFE VERSION"""
        logger.info(f"Generating PDF: {output_path}")
        
        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            doc = SimpleDocTemplate(
                output_path,
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=18
            )
            
            styles = getSampleStyleSheet()
            story = []
            
            # Title
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=26,
                textColor='#1f4788',
                spaceAfter=30,
                alignment=1  # Center
            )
            escaped_title = DocumentGenerator._escape_para(title)
            story.append(Paragraph(escaped_title, title_style))
            story.append(Spacer(1, 0.3*inch))
            
            # Content - Handle both markdown and plain text
            paragraphs = content.split('\n\n')
            content_added = False
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                try:
                    # Remove markdown headers and treat as regular text
                    if para.startswith('##'):
                        heading_text = para.lstrip('#').strip()
                        heading_text = DocumentGenerator._escape_para(heading_text)
                        if heading_text:
                            story.append(Paragraph(heading_text, styles['Heading3']))
                            story.append(Spacer(1, 0.15*inch))
                            content_added = True
                    
                    elif para.startswith('#'):
                        heading_text = para.lstrip('#').strip()
                        heading_text = DocumentGenerator._escape_para(heading_text)
                        if heading_text:
                            story.append(Paragraph(heading_text, styles['Heading2']))
                            story.append(Spacer(1, 0.2*inch))
                            content_added = True
                    
                    else:
                        # Normal paragraph - escape and split if needed
                        para_clean = DocumentGenerator._escape_para(para)
                        
                        if para_clean:
                            # Split large paragraphs to prevent ReportLab crashes
                            chunks = DocumentGenerator._split_paragraph(para_clean, max_length=800)
                            
                            for chunk in chunks:
                                if chunk.strip():
                                    story.append(Paragraph(chunk, styles['BodyText']))
                                    story.append(Spacer(1, 0.12*inch))
                                    content_added = True
                
                except Exception as e:
                    logger.warning(f"Error adding paragraph (skipping): {str(e)[:100]}")
                    continue
            
            if not content_added:
                logger.error("No content was successfully added to PDF")
                raise Exception("No content could be added to the PDF")
            
            # Bibliography/References
            if papers and len(papers) > 0:
                story.append(PageBreak())
                
                ref_style = ParagraphStyle(
                    'RefTitle',
                    parent=styles['Heading1'],
                    fontSize=16,
                    textColor='#1f4788',
                    spaceAfter=15
                )
                story.append(Paragraph("References", ref_style))
                story.append(Spacer(1, 0.2*inch))
                
                # Create bibliography entries
                for idx, paper in enumerate(papers, 1):
                    try:
                        # Format: [1] Authors (Year) - Title
                        title_text = paper.get('title', 'Unknown Title')
                        authors = paper.get('authors', [])
                        year = paper.get('year', 'N/A')
                        
                        # Escape all components
                        title_text = DocumentGenerator._escape_para(title_text)
                        
                        # Format authors
                        if authors:
                            authors_list = [DocumentGenerator._escape_para(str(a)) for a in authors[:3]]
                            authors_str = ", ".join(authors_list)
                        else:
                            authors_str = "Unknown"
                        
                        year = str(year).replace('N/A', 'N/A')  # Keep N/A as is
                        
                        citation_entry = f"[{idx}] {authors_str} ({year}) {title_text}"
                        
                        ref_para_style = ParagraphStyle(
                            f'Reference_{idx}',
                            parent=styles['Normal'],
                            fontSize=10,
                            leftIndent=20,
                            rightIndent=20,
                            spaceAfter=8
                        )
                        
                        # Split long references
                        chunks = DocumentGenerator._split_paragraph(citation_entry, max_length=600)
                        for chunk in chunks:
                            if chunk.strip():
                                story.append(Paragraph(chunk, ref_para_style))
                    
                    except Exception as e:
                        logger.warning(f"Error adding reference {idx} (skipping): {str(e)[:100]}")
                        continue
            
            # Build PDF - ensure we have content
            if len(story) <= 2:  # Only title and spacer means no content
                logger.error("No content was successfully added to PDF (story too short)")
                raise Exception("Failed to add document content to PDF")
            
            logger.info(f"Building PDF with {len(story)} elements...")
            doc.build(story)
            
            # Verify PDF was created and is not empty
            if not Path(output_path).exists():
                raise Exception("PDF file was not created")
            
            file_size = Path(output_path).stat().st_size
            if file_size == 0:
                raise Exception("PDF file is empty (0 bytes)")
            
            logger.info(f"PDF generated successfully: {output_path} ({file_size} bytes)")
            
        except Exception as e:
            logger.error(f"Error generating PDF: {e}", exc_info=True)
            raise
    
    @staticmethod
    def generate_docx(content: str, title: str, output_path: str, papers: list = None):
        """Generate DOCX document with citations and bibliography"""
        logger.info(f"Generating DOCX: {output_path}")
        
        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            doc = Document()
            
            # Title
            title_para = doc.add_heading(title, 0)
            title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            # Content
            paragraphs = content.split('\n\n')
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                # Remove markdown headers
                if para.startswith('##'):
                    heading_text = para.lstrip('#').strip()
                    if heading_text:
                        doc.add_heading(heading_text, level=3)
                elif para.startswith('#'):
                    heading_text = para.lstrip('#').strip()
                    if heading_text:
                        doc.add_heading(heading_text, level=1)
                else:
                    # Normal paragraph
                    if para.strip():
                        p = doc.add_paragraph(para)
                        p_format = p.paragraph_format
                        p_format.line_spacing = 1.5
                        p_format.space_after = Pt(12)
            
            # Bibliography/References
            if papers and len(papers) > 0:
                doc.add_page_break()
                doc.add_heading("References", level=1)
                
                # Create bibliography entries
                for idx, paper in enumerate(papers, 1):
                    try:
                        title_text = paper.get('title', 'Unknown Title')
                        authors = paper.get('authors', [])
                        year = paper.get('year', 'N/A')
                        
                        # Format authors
                        if authors:
                            authors_str = ", ".join(str(a) for a in authors[:3])
                        else:
                            authors_str = "Unknown"
                        
                        if len(authors) > 3:
                            authors_str += " et al."
                        
                        citation_entry = f"[{idx}] {authors_str} ({year}) {title_text}"
                        
                        p = doc.add_paragraph(citation_entry, style='List Number')
                        p_format = p.paragraph_format
                        p_format.left_indent = Inches(0.5)
                        p_format.space_after = Pt(6)
                    
                    except Exception as e:
                        logger.warning(f"Error adding reference {idx}: {e}")
                        continue
            
            doc.save(output_path)
            
            # Verify file was created
            if not Path(output_path).exists():
                raise Exception("DOCX file was not created")
            
            file_size = Path(output_path).stat().st_size
            if file_size == 0:
                raise Exception("DOCX file is empty")
            
            logger.info(f"DOCX generated successfully: {output_path} ({file_size} bytes)")
            
        except Exception as e:
            logger.error(f"Error generating DOCX: {e}", exc_info=True)
            raise


    
    @staticmethod
    def generate_pdf(content: str, title: str, output_path: str, papers: list = None):
        """Generate PDF document with citations and bibliography - SAFE VERSION"""
        logger.info(f"Generating PDF: {output_path}")
        
        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            doc = SimpleDocTemplate(
                output_path,
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=18
            )
            
            styles = getSampleStyleSheet()
            story = []
            
            # Title
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=26,
                textColor='#1f4788',
                spaceAfter=30,
                alignment=1  # Center
            )
            escaped_title = DocumentGenerator._escape_para(title)
            story.append(Paragraph(escaped_title, title_style))
            story.append(Spacer(1, 0.3*inch))
            
            # Content - Handle both markdown and plain text
            paragraphs = content.split('\n\n')
            content_added = False
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                try:
                    # Remove markdown headers and treat as regular text
                    if para.startswith('##'):
                        heading_text = para.lstrip('#').strip()
                        heading_text = DocumentGenerator._escape_para(heading_text)
                        if heading_text:
                            story.append(Paragraph(heading_text, styles['Heading3']))
                            story.append(Spacer(1, 0.15*inch))
                            content_added = True
                    
                    elif para.startswith('#'):
                        heading_text = para.lstrip('#').strip()
                        heading_text = DocumentGenerator._escape_para(heading_text)
                        if heading_text:
                            story.append(Paragraph(heading_text, styles['Heading2']))
                            story.append(Spacer(1, 0.2*inch))
                            content_added = True
                    
                    else:
                        # Normal paragraph - escape and split if needed
                        para_clean = DocumentGenerator._escape_para(para)
                        
                        if para_clean:
                            # Split large paragraphs to prevent ReportLab crashes
                            chunks = DocumentGenerator._split_paragraph(para_clean, max_length=800)
                            
                            for chunk in chunks:
                                if chunk.strip():
                                    story.append(Paragraph(chunk, styles['BodyText']))
                                    story.append(Spacer(1, 0.12*inch))
                                    content_added = True
                
                except Exception as e:
                    logger.warning(f"Error adding paragraph (skipping): {str(e)[:100]}")
                    continue
            
            if not content_added:
                logger.error("No content was successfully added to PDF")
                raise Exception("No content could be added to the PDF")
            
            # Bibliography/References
            if papers and len(papers) > 0:
                story.append(PageBreak())
                
                ref_style = ParagraphStyle(
                    'RefTitle',
                    parent=styles['Heading1'],
                    fontSize=16,
                    textColor='#1f4788',
                    spaceAfter=15
                )
                story.append(Paragraph("References", ref_style))
                story.append(Spacer(1, 0.2*inch))
                
                # Create bibliography entries
                for idx, paper in enumerate(papers, 1):
                    try:
                        # Format: [1] Authors (Year) - Title
                        title_text = paper.get('title', 'Unknown Title')
                        authors = paper.get('authors', [])
                        year = paper.get('year', 'N/A')
                        
                        # Escape all components
                        title_text = DocumentGenerator._escape_para(title_text)
                        
                        # Format authors
                        if authors:
                            authors_list = [DocumentGenerator._escape_para(str(a)) for a in authors[:3]]
                            authors_str = ", ".join(authors_list)
                        else:
                            authors_str = "Unknown"
                        
                        year = str(year).replace('N/A', 'N/A')  # Keep N/A as is
                        
                        citation_entry = f"[{idx}] {authors_str} ({year}) {title_text}"
                        
                        ref_para_style = ParagraphStyle(
                            f'Reference_{idx}',
                            parent=styles['Normal'],
                            fontSize=10,
                            leftIndent=20,
                            rightIndent=20,
                            spaceAfter=8
                        )
                        
                        # Split long references
                        chunks = DocumentGenerator._split_paragraph(citation_entry, max_length=600)
                        for chunk in chunks:
                            if chunk.strip():
                                story.append(Paragraph(chunk, ref_para_style))
                    
                    except Exception as e:
                        logger.warning(f"Error adding reference {idx} (skipping): {str(e)[:100]}")
                        continue
            
            # Build PDF - ensure we have content
            if len(story) <= 2:  # Only title and spacer means no content
                logger.error("No content was successfully added to PDF (story too short)")
                raise Exception("Failed to add document content to PDF")
            
            logger.info(f"Building PDF with {len(story)} elements...")
            doc.build(story)
            
            # Verify PDF was created and is not empty
            if not Path(output_path).exists():
                raise Exception("PDF file was not created")
            
            file_size = Path(output_path).stat().st_size
            if file_size == 0:
                raise Exception("PDF file is empty (0 bytes)")
            
            logger.info(f"PDF generated successfully: {output_path} ({file_size} bytes)")
            
        except Exception as e:
            logger.error(f"Error generating PDF: {e}", exc_info=True)
            raise
    
    @staticmethod
    def generate_docx(content: str, title: str, output_path: str, papers: list = None):
        """Generate DOCX document with citations and bibliography"""
        logger.info(f"Generating DOCX: {output_path}")
        
        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            doc = Document()
            
            # Title
            title_para = doc.add_heading(title, 0)
            title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            # Content
            paragraphs = content.split('\n\n')
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                # Remove markdown headers
                if para.startswith('##'):
                    heading_text = para.lstrip('#').strip()
                    if heading_text:
                        doc.add_heading(heading_text, level=3)
                elif para.startswith('#'):
                    heading_text = para.lstrip('#').strip()
                    if heading_text:
                        doc.add_heading(heading_text, level=1)
                else:
                    # Normal paragraph
                    if para.strip():
                        p = doc.add_paragraph(para)
                        p_format = p.paragraph_format
                        p_format.line_spacing = 1.5
                        p_format.space_after = Pt(12)
            
            # Bibliography/References
            if papers and len(papers) > 0:
                doc.add_page_break()
                doc.add_heading("References", level=1)
                
                # Create bibliography entries
                for idx, paper in enumerate(papers, 1):
                    try:
                        title_text = paper.get('title', 'Unknown Title')
                        authors = paper.get('authors', [])
                        year = paper.get('year', 'N/A')
                        
                        # Format authors
                        if authors:
                            authors_str = ", ".join(str(a) for a in authors[:3])
                        else:
                            authors_str = "Unknown"
                        
                        if len(authors) > 3:
                            authors_str += " et al."
                        
                        citation_entry = f"[{idx}] {authors_str} ({year}) {title_text}"
                        
                        p = doc.add_paragraph(citation_entry, style='List Number')
                        p_format = p.paragraph_format
                        p_format.left_indent = Inches(0.5)
                        p_format.space_after = Pt(6)
                    
                    except Exception as e:
                        logger.warning(f"Error adding reference {idx}: {e}")
                        continue
            
            doc.save(output_path)
            
            # Verify file was created
            if not Path(output_path).exists():
                raise Exception("DOCX file was not created")
            
            file_size = Path(output_path).stat().st_size
            if file_size == 0:
                raise Exception("DOCX file is empty")
            
            logger.info(f"DOCX generated successfully: {output_path} ({file_size} bytes)")
            
        except Exception as e:
            logger.error(f"Error generating DOCX: {e}", exc_info=True)
            raise
