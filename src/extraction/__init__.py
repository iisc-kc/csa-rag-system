"""Data extraction and preprocessing for CSA News"""

from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
from datetime import datetime
from bs4 import BeautifulSoup
import json
from pathlib import Path
from loguru import logger


@dataclass
class NewsItem:
    """Represents a single news item with metadata"""
    date: str
    title: str
    content: str
    category: str
    people: List[str]
    awards: List[str]
    department: str = "CSA"
    source_url: Optional[str] = None
    month: Optional[int] = None
    year: Optional[int] = None
    chunk_id: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string"""
        return json.dumps(self.to_dict(), indent=2)


class NewsExtractor:
    """Extract structured data from news HTML"""
    
    @staticmethod
    def parse_date(date_str: str) -> tuple[Optional[int], Optional[int], Optional[int]]:
        """
        Parse date string and return (year, month, day)
        Handles various formats like 'October 2025', '2025-10-15', etc.
        """
        try:
            # Try common formats
            for fmt in ['%B %Y', '%b %Y', '%Y-%m-%d', '%d %B %Y', '%d-%m-%Y']:
                try:
                    dt = datetime.strptime(date_str.strip(), fmt)
                    return dt.year, dt.month, dt.day
                except ValueError:
                    continue
            
            # Extract year and month if in format like "October 2025"
            parts = date_str.strip().split()
            if len(parts) >= 2:
                try:
                    year = int(parts[-1])
                    months = {
                        'january': 1, 'february': 2, 'march': 3, 'april': 4,
                        'may': 5, 'june': 6, 'july': 7, 'august': 8,
                        'september': 9, 'october': 10, 'november': 11, 'december': 12
                    }
                    month = months.get(parts[0].lower(), None)
                    if month:
                        return year, month, None
                except (ValueError, IndexError):
                    pass
            
            logger.warning(f"Could not parse date: {date_str}")
            return None, None, None
        except Exception as e:
            logger.error(f"Error parsing date '{date_str}': {e}")
            return None, None, None
    
    @staticmethod
    def extract_people(text: str) -> List[str]:
        """Extract person names from text (basic approach)"""
        # This is a placeholder - would use NER in production
        people = []
        # Look for patterns like "Prof.", "Dr.", "Mr.", "Ms." followed by names
        common_prefixes = ["Prof.", "Dr.", "Mr.", "Ms.", "Professor", "Dr", "Shri"]
        for prefix in common_prefixes:
            if prefix in text:
                # Simple extraction - in production use spaCy NER
                pass
        return people
    
    @staticmethod
    def categorize_news(content: str) -> str:
        """Categorize news based on content"""
        content_lower = content.lower()
        
        # Order matters: check appointment before promotion so "joins"/"welcome" are not mis-labeled as promotions
        categories = {
            "appointment": ["appointed", "appointment", "joined", "join", "welcomes", "welcome", "assistant professor", "join csa"],
            "promotion": ["promoted", "promotion", "elevated", "associate professor", "full professor"],
            "award": ["award", "honor", "recognition", "rashtriya vigyan", "acm", "medal", "prize"],
            "publication": ["published", "publication", "paper", "journal", "research"],
            "fellowship": ["fellowship", "fellow"],
            "student": ["student", "scholar", "phd", "postdoc"],
            "condolence": ["condolence", "tribute", "passed away", "memory"],
            "departmental": ["department", "seminar", "workshop", "conference"],
        }
        
        for category, keywords in categories.items():
            if any(keyword in content_lower for keyword in keywords):
                return category
        
        return "general"
    
    def extract_from_html(self, html_content: str, source_url: Optional[str] = None) -> List[NewsItem]:
        """Extract news items from HTML content"""
        soup = BeautifulSoup(html_content, 'html.parser')
        news_items = []
        
        # Remove script and style elements
        for tag in soup(['script', 'style']):
            tag.decompose()
        
        # This is a generic extractor - customize based on actual HTML structure
        # Extract text and structure
        text = soup.get_text(separator='\n', strip=True)
        
        logger.info(f"Extracted text from HTML (length: {len(text)} characters)")
        
        return news_items
    
    def extract_from_text(self, text: str, date: str = None, source_url: str = None) -> NewsItem:
        """
        Extract and structure a news item from plain text
        
        Args:
            text: News content text
            date: Date of the news
            source_url: URL source of the news
            
        Returns:
            NewsItem with extracted information
        """
        # Clean text
        text = text.strip()
        
        # Extract title (usually first line or first sentence)
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        title = lines[0] if lines else text[:100]
        
        # Parse date
        year, month, day = self.parse_date(date or "")
        
        # Categorize
        category = self.categorize_news(text)
        
        # Extract people (basic)
        people = self.extract_people(text)
        
        # Extract awards mentioned
        award_keywords = ["award", "honor", "fellowship", "prize", "puraskr", "padma"]
        awards = [word for word in text.split() if any(kw in word.lower() for kw in award_keywords)]
        
        return NewsItem(
            date=date or "Unknown",
            title=title,
            content=text,
            category=category,
            people=people,
            awards=awards,
            month=month,
            year=year,
            source_url=source_url
        )


class DataPreprocessor:
    """Preprocess extracted data for RAG"""
    
    @staticmethod
    def deduplicate(news_items: List[NewsItem]) -> List[NewsItem]:
        """Remove duplicate news items using content hash"""
        import hashlib
        seen = set()
        unique_items = []
        
        for item in news_items:
            # Use content hash for better deduplication
            # Remove common headers/footers before hashing
            content_clean = item.content.lower()
            # Remove timestamps and URLs that may vary
            import re
            content_clean = re.sub(r'\d{1,2}:\d{2}\s*(?:AM|PM)', '', content_clean)
            content_clean = re.sub(r'https?://\S+', '', content_clean)
            
            # Create hash of actual content (not just title)
            content_hash = hashlib.md5(content_clean.encode()).hexdigest()[:16]
            signature = (content_hash, item.category)
            
            if signature not in seen:
                seen.add(signature)
                unique_items.append(item)
            else:
                logger.debug(f"Removed duplicate: {item.title[:50]}")
        
        logger.info(f"Deduplication: {len(news_items)} items -> {len(unique_items)} unique items")
        return unique_items
    
    @staticmethod
    def chunk_news_items(news_items: List[NewsItem], chunk_strategy: str = "news-item") -> List[Dict]:
        """
        Create chunks for embedding
        
        Args:
            news_items: List of NewsItem objects
            chunk_strategy: "news-item" or "hybrid"
            
        Returns:
            List of chunks with metadata
        """
        chunks = []
        
        for idx, item in enumerate(news_items):
            if chunk_strategy == "news-item":
                # Each news item is one chunk
                chunk = {
                    "chunk_id": f"chunk_{idx:06d}",
                    "content": item.content,
                    "title": item.title,
                    "metadata": {
                        "date": item.date,
                        "year": item.year,
                        "month": item.month,
                        "category": item.category,
                        "people": item.people,
                        "awards": item.awards,
                        "department": item.department,
                        "source_url": item.source_url
                    }
                }
                chunks.append(chunk)
            
            elif chunk_strategy == "hybrid":
                # Group related items or split large ones
                if len(item.content) > 1500:
                    # Split large items
                    sentences = item.content.split('.')
                    current_chunk = []
                    
                    for sentence in sentences:
                        current_chunk.append(sentence)
                        chunk_text = '. '.join(current_chunk)
                        
                        if len(chunk_text) > 500:
                            chunk_category = self.categorize_news(chunk_text)
                            chunk = {
                                "chunk_id": f"chunk_{idx:06d}_{len(chunks)}",
                                "content": chunk_text,
                                "title": item.title,
                                "metadata": {
                                    "date": item.date,
                                    "year": item.year,
                                    "month": item.month,
                                    "category": chunk_category,
                                    "people": item.people,
                                    "awards": item.awards,
                                    "department": item.department,
                                    "source_url": item.source_url
                                }
                            }
                            chunks.append(chunk)
                            current_chunk = []
                    
                    # Add remaining
                    if current_chunk:
                        chunk_category = self.categorize_news('. '.join(current_chunk))
                        chunk = {
                            "chunk_id": f"chunk_{idx:06d}_{len(chunks)}",
                            "content": '. '.join(current_chunk),
                            "title": item.title,
                            "metadata": {
                                "date": item.date,
                                "year": item.year,
                                "month": item.month,
                                "category": chunk_category,
                                "people": item.people,
                                "awards": item.awards,
                                "department": item.department,
                                "source_url": item.source_url
                            }
                        }
                        chunks.append(chunk)
                else:
                    # Keep as single chunk but recategorize on chunk content
                    chunk_category = self.categorize_news(item.content)
                    chunk = {
                        "chunk_id": f"chunk_{idx:06d}",
                        "content": item.content,
                        "title": item.title,
                        "metadata": {
                            "date": item.date,
                            "year": item.year,
                            "month": item.month,
                            "category": chunk_category,
                            "people": item.people,
                            "awards": item.awards,
                            "department": item.department,
                            "source_url": item.source_url
                        }
                    }
                    chunks.append(chunk)
        
        logger.info(f"Created {len(chunks)} chunks from {len(news_items)} news items")
        return chunks
    
    @staticmethod
    def save_chunks(chunks: List[Dict], output_path: str) -> None:
        """Save chunks to JSON file"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(chunks, f, indent=2)
        
        logger.info(f"Saved {len(chunks)} chunks to {output_path}")
    
    @staticmethod
    def load_chunks(input_path: str) -> List[Dict]:
        """Load chunks from JSON file"""
        with open(input_path, 'r') as f:
            chunks = json.load(f)
        
        logger.info(f"Loaded {len(chunks)} chunks from {input_path}")
        return chunks
