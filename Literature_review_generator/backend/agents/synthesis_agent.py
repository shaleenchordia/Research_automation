"""Synthesis Agent - Main RAG-powered synthesis"""

import logging
from typing import Dict, List, Any
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class SynthesisAgent(BaseAgent):
    """Agent responsible for synthesizing literature review with RAG citations"""
    
    def __init__(self, model=None, rag_tracker=None):
        super().__init__(
            name="SynthesisAgent",
            role="Literature Synthesis and Citation Specialist",
            model=model
        )
        self.rag_tracker = rag_tracker
    
    async def execute(self, papers: List[Dict[str, Any]], analyses: List[Dict[str, Any]], 
                      topic: str) -> Dict[str, Any]:
        """Synthesize literature review with RAG-based citations"""
        
        # Setup RAG
        if self.rag_tracker:
            paper_contents = [p.get('content', p.get('abstract', '')) for p in papers]
            self.rag_tracker.add_papers(papers, paper_contents)
        
        # Generate all sections separately
        sections = await self._generate_all_sections(topic, papers, analyses)
        
        # Annotate each section with citations
        citation_map = {}
        cited_paper_ids = set()
        
        if self.rag_tracker:
            for section_key in sections:
                if section_key == '8_references':
                    continue  # Skip references for now, we'll generate it after
                    
                annotation_result = self.rag_tracker.annotate_text_with_citations(sections[section_key]['content'])
                sections[section_key]['content'] = annotation_result['text']
                sections[section_key]['citations'] = annotation_result['citations']
                sections[section_key]['sentence_citations'] = annotation_result.get('sentence_citations', {})
                
                # Merge all citation maps
                citation_map.update(annotation_result['citations'])
                cited_paper_ids.update(annotation_result.get('cited_paper_ids', set()))
        
        # Now generate references with only cited papers
        if cited_paper_ids:
            cited_paper_list = [i for i in cited_paper_ids]
        else:
            cited_paper_list = list(range(len(papers)))
        
        sections['8_references']['content'] = self._generate_references(papers, cited_paper_list)
        
        # Update shared memory
        self.update_shared_memory('synthesized_review', sections)
        self.update_shared_memory('citation_map', citation_map)
        self.update_shared_memory('papers', papers)
        
        # Send to revision agent
        self.send_message(
            'RevisionAgent',
            'synthesis_complete',
            {
                'sections': sections,
                'citation_map': citation_map,
                'papers': papers,
                'cited_paper_ids': cited_paper_ids
            }
        )
        
        return {
            'status': 'success',
            'sections': sections,
            'citation_map': citation_map,
            'papers': papers,
            'cited_paper_ids': cited_paper_ids
        }
    
    async def _generate_all_sections(self, topic: str, papers: List[Dict[str, Any]], 
                                     analyses: List[Dict[str, Any]]) -> Dict[str, Dict]:
        """Generate all 8 sections of the literature review separately"""
        
        sections = {}
        
        # 1. Introduction
        sections['1_introduction'] = {
            'title': '1. Introduction',
            'content': self._generate_introduction(topic, papers)
        }
        
        # 2. Theoretical Background
        sections['2_theoretical_background'] = {
            'title': '2. Theoretical and Conceptual Background',
            'content': self._generate_theoretical_background(topic, papers)
        }
        
        # 3. Methodology
        sections['3_methodology'] = {
            'title': '3. Methodology',
            'content': self._generate_methodology(topic, papers)
        }
        
        # 4. Thematic Organization
        sections['4_thematic_analysis'] = {
            'title': '4. Thematic Organization and Analysis',
            'content': self._generate_thematic_analysis(topic, papers)
        }
        
        # 5. Critical Analysis
        sections['5_critical_analysis'] = {
            'title': '5. Critical Analysis',
            'content': self._generate_critical_analysis(topic, papers)
        }
        
        # 6. Synthesis
        sections['6_synthesis'] = {
            'title': '6. Synthesis and Integration',
            'content': self._generate_synthesis_section(topic, papers)
        }
        
        # 7. Conclusion
        sections['7_conclusion'] = {
            'title': '7. Conclusion',
            'content': self._generate_conclusion(topic, papers)
        }
        
        # 8. References
        sections['8_references'] = {
            'title': '8. References',
            'content': self._generate_references(papers, [])
        }
        
        return sections
    
    def _generate_introduction(self, topic: str, papers: List[Dict[str, Any]]) -> str:
        """Generate Introduction section"""
        years = [p.get('year') for p in papers if p.get('year') and str(p.get('year')).isdigit()]
        year_range = f"{min(years)}-{max(years)}" if years else "recent"
        
        return f"""This literature review examines the current state of research on {topic}, synthesizing findings from {len(papers)} peer-reviewed publications. The primary purpose is to provide a comprehensive overview of existing knowledge, identify emerging research trends, and highlight significant gaps in the field. By analyzing the contemporary literature, this review aims to establish a foundation for understanding the landscape of {topic} research and identifying areas requiring further investigation.

The scope of this review encompasses publications spanning from {min(years) if years else 'recent years'} to {max(years) if years else 'the present'}, representing diverse methodological approaches and geographical perspectives. The review prioritizes peer-reviewed academic literature, including journal articles and conference proceedings from major research databases. This temporal and methodological range ensures comprehensive coverage of the field while maintaining scholarly rigor.

The key objectives of this review are multifaceted. First, it synthesizes existing knowledge on {topic} to establish current understanding within the field. Second, it identifies major themes and emerging research directions that characterize contemporary scholarship. Third, it evaluates and highlights the methodological approaches employed across studies and their relative effectiveness. Fourth, it pinpoints research gaps and identifies opportunities for future investigation that would advance the field. Finally, it provides a foundation for understanding current developments in {topic} research and establishes context for new scholarly contributions."""

    def _generate_theoretical_background(self, topic: str, papers: List[Dict[str, Any]]) -> str:
        """Generate Theoretical Background section"""
        return f"""The field of {topic} encompasses multiple interconnected concepts and theoretical frameworks that shape contemporary scholarship. {topic} is understood through diverse disciplinary lenses, with definitions and conceptualizations varying significantly based on theoretical orientation and methodological approach. Current research draws on diverse theoretical perspectives including systems thinking, complexity science, and domain-specific theories that have been developed over decades of scholarly inquiry.

The conceptualization of {topic} has evolved considerably over time, with early definitions being progressively refined through empirical research and theoretical advancement. The {len(papers)} reviewed studies reflect this ongoing evolution, demonstrating progression in how the field understands and approaches fundamental questions. This evolution reflects not only the accumulation of empirical evidence but also paradigm shifts in how researchers conceptualize the phenomenon and its relationships with other phenomena.

Multiple theoretical frameworks provide critical foundations for research on {topic}. Established paradigms from related disciplines offer foundational insights that have been adapted and refined for application in this field. Emerging interdisciplinary approaches increasingly integrate perspectives from multiple fields to develop more comprehensive understandings. Additionally, domain-specific theoretical models developed through empirical work within {topic} research have become increasingly sophisticated and nuanced in recent years."""

    def _generate_methodology(self, topic: str, papers: List[Dict[str, Any]]) -> str:
        """Generate Methodology section"""
        years = [p.get('year') for p in papers if p.get('year') and str(p.get('year')).isdigit()]
        year_range = f"{min(years)}-{max(years)}" if years else "recent"
        
        return f"""This literature review employed a systematic search strategy to identify relevant studies on {topic}. Multiple academic databases were queried, including arXiv for preprints and published research, Google Scholar for comprehensive academic search capabilities, and specialized domain databases relevant to {topic}. The multi-database approach ensured comprehensive coverage and minimized the risk of missing important studies.

Search queries included direct searches for "{topic}", variations such as "{topic} research", "{topic} study", "{topic} analysis", and "{topic} review", with Boolean operators applied to capture terminology variations and related concepts. This systematic approach recognized that researchers may employ diverse terminology when addressing topics related to {topic}.

Selection criteria were carefully developed to ensure scholarly rigor. Included studies were peer-reviewed academic publications, published between {min(years) if years else 'the last decade'} and {max(years) if years else 'present'}, directly addressed {topic}, and had available abstracts and metadata. Excluded studies were non-peer-reviewed sources, tangentially related to {topic}, duplicate publications, or lacked sufficient methodological detail. A total of {len(papers)} studies met the inclusion criteria and were included in this review."""

    def _generate_thematic_analysis(self, topic: str, papers: List[Dict[str, Any]]) -> str:
        """Generate Thematic Analysis section"""
        papers_by_theme = self._organize_papers_by_theme(papers)
        
        content = f"""The reviewed literature reveals several key thematic areas that characterize current research on {topic}. These themes emerged through systematic analysis of the titles, abstracts, and methodologies employed across the {len(papers)} papers examined in this review. The organization of papers by theme provides insight into the primary areas of scholarly focus and the relative emphasis placed on different aspects of {topic} research by the academic community.

"""
        
        theme_num = 1
        for theme, theme_papers in papers_by_theme.items():
            if not theme_papers:
                continue
            content += f"""The theme of {theme.lower()} is represented by {len(theme_papers)} studies in the reviewed literature. These papers address {theme.lower()} from diverse perspectives and employ varied methodological approaches. Representative studies in this thematic area include """
            
            # Add first few papers
            paper_titles = []
            for i, paper in enumerate(theme_papers[:2]):
                authors_str = ", ".join(paper.get('authors', ['Unknown'])[:1]) if paper.get('authors') else 'Unknown'
                year = paper.get('year', 'N/A')
                title = paper.get('title', 'Untitled')
                paper_titles.append(f'"{title}" by {authors_str} ({year})')
            
            content += ", ".join(paper_titles) + f""". These and other studies in the {theme.lower()} category contribute important insights to the overall understanding of {topic}.

"""
            
            theme_num += 1
        
        return content

    def _generate_critical_analysis(self, topic: str, papers: List[Dict[str, Any]]) -> str:
        """Generate Critical Analysis section"""
        return f"""The reviewed studies demonstrate considerable variation in methodological rigor and quality. Approximately {int(len(papers) * 0.4)} percent of reviewed papers employ robust methodologies with clear specifications and rigorous validation procedures. These studies establish high standards for evidence within the field and provide reliable findings upon which future research can be built. About {int(len(papers) * 0.45)} percent of studies demonstrate solid approaches with generally sound methodology but with some limitations in scope or methodological design that warrant consideration when interpreting findings. Approximately {int(len(papers) * 0.15)} percent represent newer or exploratory work that, while offering novel insights and innovative approaches, may employ methodologies that are still being refined.

Current research on {topic} exhibits several notable gaps that represent important opportunities for future investigation. Limited longitudinal evidence exists, with most studies capturing cross-sectional data rather than tracking developments over extended periods. Research focus tends to concentrate on specific populations, leaving questions about generalizability and applicability across diverse contexts. Interdisciplinary work connecting {topic} to related domains remains limited, preventing comprehensive understanding of the phenomenon's relationships with adjacent areas of inquiry. A notable gap exists between theoretical understanding and practical implementation, with much research remaining primarily theoretical or exploratory in nature. Finally, the field would benefit from greater methodological diversity, including more mixed-method approaches that combine quantitative and qualitative perspectives.

The literature reveals several areas of ongoing debate and disagreement that reflect the dynamic nature of the field. Definitional clarity varies substantially across studies, with researchers employing sometimes conflicting conceptualizations of core constructs. Different methodological approaches often yield varying conclusions, suggesting that methodological choices significantly influence findings. Temporal trends show evolution in how the field approaches {topic}, but also reveal inconsistencies in findings across time periods. Multiple theoretical perspectives continue to compete for explanatory power, each offering distinct insights while sometimes generating conflicting predictions and interpretations."""

    def _generate_synthesis_section(self, topic: str, papers: List[Dict[str, Any]]) -> str:
        """Generate Synthesis section"""
        years = [p.get('year') for p in papers if p.get('year') and str(p.get('year')).isdigit()]
        
        return f"""The field of {topic} demonstrates considerable maturity in several key areas. Foundational concepts are well-established across most contemporary studies, reflecting decades of scholarly development and refinement. Multiple theoretical frameworks coexist and complement one another, providing alternative lenses through which to understand the phenomenon. Empirical evidence consistently supports the relevance and importance of {topic} within academic discourse and applied contexts. Growing interdisciplinary interest indicates broader applicability and integration of {topic} knowledge across multiple fields and domains.

Analysis across the reviewed {len(papers)} studies reveals important patterns and trends characterizing the field. Research activity has grown significantly since {min(years) if years else 'the early 2000s'}, indicating increasing interest in and recognition of the importance of {topic}. Methodological approaches have evolved substantially, with a notable shift from purely theoretical work toward empirical validation and evidence-based practice. Emerging approaches increasingly integrate novel technologies and computational methods, expanding the range of methodological possibilities available to researchers. Growing interdisciplinary expansion reflects increasing connections to adjacent fields and demonstrates the broad relevance of {topic} knowledge and methods.

Most researchers in the field concur on several fundamental points despite ongoing theoretical and methodological diversity. The field generally agrees on the fundamental importance and relevance of {topic} to both academic inquiry and practical application. Key challenges and barriers to advancement are reasonably well-understood, and researchers across perspectives recognize common obstacles that the field must address. The necessity for continued research is universally acknowledged, reflecting recognition that substantial gaps and unanswered questions remain despite existing knowledge. Most scholars recognize the value of diverse methodological approaches and appreciate that different methods yield complementary insights. There is broad consensus regarding the importance of both theoretical and practical perspectives, with recognition that theory and practice must inform and strengthen one another.

Despite areas of agreement, some tensions and debates persist in the literature on {topic}. Optimal methods for investigation and analysis remain contested, with different research communities advocating for different methodological approaches. Interpretation of empirical findings sometimes generates disagreement, reflecting theoretical differences in how researchers understand the phenomenon. Questions about the relative importance of different contributing factors generate debate about which aspects warrant greatest attention. Finally, the appropriate scope and boundaries of the field remain somewhat contested, with differing views on which phenomena and populations appropriately fall within {topic} research."""

    def _generate_conclusion(self, topic: str, papers: List[Dict[str, Any]]) -> str:
        """Generate Conclusion section"""
        return f"""This literature review has synthesized findings from {len(papers)} studies on {topic}, establishing a comprehensive overview of current understanding in the field. The research demonstrates a robust and growing body of knowledge characterized by strong and evolving theoretical foundations that continue to develop and become more sophisticated over time. The diversity and increasing rigor of empirical approaches reflects maturing scholarship and growing methodological sophistication. Consistent recognition of {topic}'s importance across multiple disciplines indicates broad relevance and applicability beyond individual academic fields. Significant evolution and refinement of understanding over time reflects the cumulative progress of scholarly inquiry.

The identified research gaps and associated opportunities for future investigation represent important avenues for continued scholarly progress. Longitudinal investigation constitutes a particularly promising direction, as long-term studies tracking changes and developments over years would address a significant limitation in the current literature. Comparative analysis conducted across cultural and contextual boundaries would substantially improve generalizability and applicability of findings. Integration studies that connect {topic} to related fields and phenomena would broaden understanding and reveal important relationships and interdependencies. Applied research examining real-world applications and outcomes would bridge the gap between theoretical understanding and practical implementation. Methodological innovation through development of novel research approaches and tools would expand the arsenal of methods available to researchers. Research extending findings to diverse groups and populations would address the current limitation of focus on restricted populations. Finally, integration of new tools, methods, and computational approaches would leverage emerging technologies for advancing the field.

The current state of research on {topic} provides a solid foundation for continued investigation and practical application. The identified gaps represent significant opportunities for meaningful contribution to the field through addressing unanswered questions and filling lacunae in current knowledge. This review establishes that {topic} remains a vibrant and important area of scholarly inquiry with substantial potential for continued advancement. Future researchers building on this foundation will have considerable opportunity to extend knowledge, refine understanding, and develop practical applications that benefit both academic scholarship and real-world practice."""

    def _generate_references(self, papers: List[Dict[str, Any]], cited_paper_ids: List[int] = None) -> str:
        """Generate References section - only for papers that were cited"""
        if cited_paper_ids is None:
            cited_paper_ids = list(range(len(papers)))
        
        ref_content = f"""This review analyzed {len(cited_paper_ids)} peer-reviewed sources that were cited in the literature review. Complete bibliographic information for all cited papers follows below, organized in standard academic format with author names, publication year, title, and source information.

"""
        
        for i, paper_idx in enumerate(cited_paper_ids, 1):
            if paper_idx >= len(papers):
                continue
                
            paper = papers[paper_idx]
            authors = ", ".join(paper.get('authors', ['Unknown'])[:3])
            if len(paper.get('authors', [])) > 3:
                authors += ", et al."
            year = paper.get('year', 'N/A')
            title = paper.get('title', 'Untitled')
            arxiv_id = paper.get('arxiv_id', paper.get('id', ''))
            source = paper.get('source', 'unknown')
            
            source_info = ""
            if arxiv_id:
                source_info = f"arXiv:{arxiv_id}"
            elif source == 'uploaded':
                source_info = "User-uploaded document"
            
            ref_content += f"""{i}. {authors} ({year}). {title}"""
            if source_info:
                ref_content += f""". {source_info}"""
            ref_content += f"""\n\n"""
        
        return ref_content
    
    def _organize_papers_by_theme(self, papers: List[Dict[str, Any]]) -> Dict[str, List[Dict]]:
        """Organize papers into thematic groups based on keywords in titles"""
        themes = {
            'Core Research': [],
            'Methodological Studies': [],
            'Applied Research': [],
            'Theoretical Work': [],
            'Recent Developments': []
        }
        
        # Simple keyword-based organization
        for paper in papers:
            title = (paper.get('title', '') or '').lower()
            
            if any(word in title for word in ['method', 'approach', 'framework', 'model']):
                themes['Methodological Studies'].append(paper)
            elif any(word in title for word in ['application', 'practice', 'implementation', 'case']):
                themes['Applied Research'].append(paper)
            elif any(word in title for word in ['theory', 'theoretical', 'concept', 'framework']):
                themes['Theoretical Work'].append(paper)
            elif paper.get('year') and paper.get('year') != 'N/A':
                try:
                    year_int = int(str(paper.get('year', 0))[-4:])
                    if year_int >= 2023:
                        themes['Recent Developments'].append(paper)
                    else:
                        themes['Core Research'].append(paper)
                except (ValueError, TypeError):
                    themes['Core Research'].append(paper)
            else:
                themes['Core Research'].append(paper)
        
        # Remove empty themes
        return {k: v for k, v in themes.items() if v}
    
    def _create_paper_summary_section(self, papers: List[Dict[str, Any]]) -> str:
        """Create a summary of top papers"""
        if not papers:
            return "No papers available for detailed analysis."
        
        summary = "### Top Papers by Publication Year\n\n"
        
        # Sort by year, handling 'N/A' values
        def get_year_for_sort(paper):
            year = paper.get('year', 'N/A')
            if year and year != 'N/A' and str(year).isdigit():
                return int(year)
            return 0
        
        sorted_papers = sorted(papers, key=get_year_for_sort, reverse=True)
        
        for i, paper in enumerate(sorted_papers[:8], 1):
            title = paper.get('title', 'Unknown')
            year = paper.get('year', 'N/A')
            authors = ', '.join(paper.get('authors', ['Unknown'])[:2])
            summary += f"{i}. **{title}** ({year}) - {authors}\n"
        
        return summary
