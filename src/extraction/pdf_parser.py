"""PDF extraction utilities for CSA News"""

import re
from pathlib import Path
from typing import List, Dict, Optional
from loguru import logger

try:
    import PyPDF2
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    logger.warning("PDF libraries not installed. Run: pip install PyPDF2 pdfplumber")


class PDFExtractor:
    """Extract text from PDF files"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean extracted text by removing navigation, URLs, and noise"""
        import re
        
        # Remove URLs
        text = re.sub(r'https?://[^\s\)]+', '', text)
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        # Remove navigation elements
        nav_patterns = [
            r'Home \(.*?\)',
            r'About Us \(.*?\)',
            r'Contact Us \(.*?\)',
            r'Quick Links',
            r'Copyright ©.*',
            r'Explore\s+Home.*?Resources',
            r'\d+/\d+\s*$',  # Page numbers at end
        ]
        for pattern in nav_patterns:
            text = re.sub(pattern, '', text, flags=re.DOTALL)

        # Remove per-line timestamp/footer like "1/13/26, 12:41 AM CSA – IISc Bangalore"
        text = re.sub(r'^\d{1,2}/\d{1,2}/\d{2,4}.*?CSA\s+–\s+IISc\s+Bangalore.*$', '', text, flags=re.MULTILINE)
        
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        
        return text.strip()
    
    @staticmethod
    def extract_with_pypdf2(pdf_path: str) -> str:
        """Extract text using PyPDF2"""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            logger.error(f"Error extracting with PyPDF2: {e}")
        return text
    
    @staticmethod
    def extract_with_pdfplumber(pdf_path: str) -> str:
        """Extract text using pdfplumber (better for tables)"""
        text = ""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            logger.error(f"Error extracting with pdfplumber: {e}")
        return text
    
    @staticmethod
    def extract_text(pdf_path: str, method: str = "pdfplumber") -> str:
        """
        Extract text from PDF file
        
        Args:
            pdf_path: Path to PDF file
            method: Extraction method ('pypdf2' or 'pdfplumber')
            
        Returns:
            Extracted text
        """
        if not PDF_SUPPORT:
            raise ImportError("PDF libraries not installed. Run: pip install PyPDF2 pdfplumber")
        
        logger.info(f"Extracting text from: {pdf_path}")
        
        if method == "pdfplumber":
            text = PDFExtractor.extract_with_pdfplumber(pdf_path)
            if not text.strip():
                logger.warning("pdfplumber failed, trying PyPDF2...")
                text = PDFExtractor.extract_with_pypdf2(pdf_path)
        else:
            text = PDFExtractor.extract_with_pypdf2(pdf_path)
        
        # Clean the extracted text
        text = PDFExtractor.clean_text(text)
        
        logger.info(f"Extracted {len(text)} characters from {Path(pdf_path).name}")
        return text
    
    @staticmethod
    def split_into_news_items(text: str) -> List[Dict[str, str]]:
        """
        Split PDF text into individual news items by date sections,
        then further split within each section to separate individual items
        
        Args:
            text: Extracted PDF text
            
        Returns:
            List of news item dictionaries
        """
        news_items = []
        
        # Pattern to detect month-year headers (e.g., "Nov 2024", "December 2025")
        month_year_pattern = r'^((?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4})$'
        
        lines = text.split('\n')
        current_section = []
        current_date = "Unknown"
        date_sections = []  # Store sections by date first
        
        # First pass: split by month-year headers
        for line in lines:
            line_stripped = line.strip()
            
            # Check if this line is a month-year header
            if re.match(month_year_pattern, line_stripped, re.IGNORECASE):
                # Save previous section if it exists
                if current_section:
                    date_sections.append({
                        'date': current_date,
                        'content': '\n'.join(current_section).strip()
                    })
                
                # Start new section
                current_date = line_stripped
                current_section = [line]
            else:
                current_section.append(line)
        
        # Add the last section
        if current_section:
            date_sections.append({
                'date': current_date,
                'content': '\n'.join(current_section).strip()
            })
        
        # Second pass: split each date section into individual news items
        for section in date_sections:
            section_content = section['content']
            date = section['date']

            # Extract explicit chair/HoD announcements directly if present
            match = re.search(r'Prof\.\s+Chiranjib Bhattacharyya takes charge as the Chair of CSA Department\.?', section_content)
            if match:
                sentence = match.group(0)
                news_items.append({
                    'title': sentence,
                    'content': f"{date}\n{sentence}",
                    'date': date,
                    'source': 'PDF'
                })
            
            # Split by double/triple newlines to separate coarse news blocks
            subsections = re.split(r'\n\s*\n+', section_content)
            
            refined_subsections = []
            for subsection in subsections:
                # Further split inside a block whenever there is a "Congratulations to" marker
                # This separates appointment notes (e.g., "CSA Welcomes ... joined ...") from award blurbs that follow.
                if 'Congratulations to' in subsection:
                    refined_subsections.extend(re.split(r'(?=Congratulations to )', subsection))
                else:
                    refined_subsections.append(subsection)

            # Third pass: if a subsection mixes an appointment line with an award in the same paragraph, split by sentence boundaries
            final_subsections = []
            for sub in refined_subsections:
                if 'takes charge' in sub and 'receives' in sub:
                    # Split on newlines first, then on sentence boundaries
                    by_newline = re.split(r'\n(?=[A-Z])', sub)
                    pieces = []
                    for p in by_newline:
                        pieces.extend(re.split(r'(?<=\.)\s+(?=[A-Z])', p))
                    final_subsections.extend(pieces)
                else:
                    final_subsections.append(sub)
            
            for subsection in final_subsections:
                subsection = subsection.strip()
                
                # Skip very short sections or just the date header, but keep short appointment lines
                if subsection == date:
                    continue
                if len(subsection) < 80 and 'takes charge' not in subsection.lower() and 'joins csa' not in subsection.lower():
                    continue
                
                # Extract first meaningful line as title
                lines_in_sub = [l.strip() for l in subsection.split('\n') if l.strip() and l.strip() != date]
                
                # Skip if it's only navigation/boilerplate; allow real content even if it contains navigation footer
                if not lines_in_sub:
                    continue
                if any(nav in subsection.lower() for nav in ['©', 'iisc bangalore', 'csa – iisc']) and len(subsection) < 120:
                    continue
                
                title = lines_in_sub[0] if lines_in_sub else subsection[:100]
                
                # Only add if it has meaningful content
                if len(subsection) > 80:
                    news_items.append({
                        'title': title,
                        'content': subsection,
                        'date': date,
                        'source': 'PDF'
                    })
        
        # If no sections found by date pattern, try alternative splitting
        if not news_items:
            # Fallback: split by multiple newlines
            date_pattern = r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4})'
            sections = re.split(r'\n\s*\n\s*\n+', text)
            
            for section in sections:
                section = section.strip()
                if len(section) < 50:  # Skip very short sections
                    continue
                
                # Try to find a date in this section
                date_match = re.search(date_pattern, section)
                date = date_match.group(0) if date_match else "Unknown"
                
                # Extract first line as potential title
                lines = [l.strip() for l in section.split('\n') if l.strip()]
                title = lines[0] if lines else section[:100]
                
                news_items.append({
                    'title': title,
                    'content': section,
                    'date': date,
                    'source': 'PDF'
                })
        
        # If no clear sections found, treat whole text as one item
        if not news_items:
            news_items.append({
                'title': text.split('\n')[0][:100] if text else 'News',
                'content': text,
                'date': 'Unknown',
                'source': 'PDF'
            })
        
        logger.info(f"Split text into {len(news_items)} news items")
        return news_items
    
    @staticmethod
    def extract_all_pdfs(pdf_dir: str) -> List[Dict[str, str]]:
        """
        Extract text from all PDFs in a directory
        
        Args:
            pdf_dir: Directory containing PDF files
            
        Returns:
            List of all extracted news items
        """
        pdf_path = Path(pdf_dir)
        all_news_items = []
        
        pdf_files = list(pdf_path.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDF files in {pdf_dir}")
        
        for pdf_file in pdf_files:
            try:
                text = PDFExtractor.extract_text(str(pdf_file))
                news_items = PDFExtractor.split_into_news_items(text)
                
                # Add source file to each item
                for item in news_items:
                    item['source_file'] = pdf_file.name
                
                all_news_items.extend(news_items)
                logger.info(f"Extracted {len(news_items)} items from {pdf_file.name}")
                
            except Exception as e:
                logger.error(f"Error processing {pdf_file.name}: {e}")
        
        logger.info(f"Total extracted: {len(all_news_items)} news items from {len(pdf_files)} PDFs")
        return all_news_items
