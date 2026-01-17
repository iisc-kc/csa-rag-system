"""Query enhancement and processing utilities"""

import re
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
from loguru import logger


class QueryEnhancer:
    """Enhance and expand user queries for better retrieval"""
    
    # Temporal keywords mapping
    TEMPORAL_KEYWORDS = {
        'recent': (-6, 'months'),
        'latest': (-6, 'months'),
        'new': (-3, 'months'),
        'old': (-12, 'months'),
        'yesterday': (-1, 'days'),
        'today': (0, 'days'),
        'this week': (-7, 'days'),
        'this month': (-30, 'days'),
        'this year': (None, None),  # Current year
        'last year': (-1, 'years'),
        'last month': (-1, 'months'),
        'last week': (-1, 'weeks'),
    }
    
    # Category synonyms
    CATEGORY_SYNONYMS = {
        'award': ['award', 'honor', 'recognition', 'prize', 'achievement'],
        'promotion': ['promotion', 'promoted', 'appointed', 'became'],
        'publication': ['published', 'paper', 'journal', 'research', 'research paper'],
        'fellowship': ['fellowship', 'fellow', 'postdoc', 'visiting'],
        'student': ['student', 'scholar', 'phd', 'graduate', 'postdoctoral'],
        'achievement': ['achievement', 'accomplishment', 'success'],
    }
    
    @staticmethod
    def extract_temporal_filters(query: str) -> Optional[Dict]:
        """
        Extract temporal filters from query
        
        Args:
            query: User query
            
        Returns:
            Dictionary with temporal filter or None
        """
        query_lower = query.lower()
        
        for keyword, time_delta in QueryEnhancer.TEMPORAL_KEYWORDS.items():
            if keyword in query_lower:
                if time_delta[1] == 'years':
                    target_date = datetime.now() - timedelta(years=time_delta[0])
                elif time_delta[1] == 'months':
                    target_date = datetime.now() - timedelta(days=time_delta[0]*30)
                elif time_delta[1] == 'weeks':
                    target_date = datetime.now() - timedelta(weeks=time_delta[0])
                elif time_delta[1] == 'days':
                    target_date = datetime.now() - timedelta(days=time_delta[0])
                else:
                    target_date = None
                
                return {
                    'keyword': keyword,
                    'start_date': target_date,
                    'temporal_boost': True
                }
        
        return None
    
    @staticmethod
    def expand_abbreviations(query: str) -> str:
        """
        Expand common abbreviations in academic context
        
        Args:
            query: User query
            
        Returns:
            Expanded query
        """
        abbreviations = {
            'prof': 'professor',
            'dr': 'doctor',
            'phd': 'doctorate',
            'cs': 'computer science',
            'ai': 'artificial intelligence',
            'ml': 'machine learning',
            'nlp': 'natural language processing',
            'cv': 'computer vision',
            'acm': 'association for computing machinery',
            'ieee': 'institute of electrical and electronics engineers',
            'iisc': 'indian institute of science',
            'csa': 'computer science and automation',
        }
        
        query_words = query.lower().split()
        expanded_words = []
        
        for word in query_words:
            # Remove punctuation for matching
            clean_word = re.sub(r'[^a-z0-9]', '', word)
            expansion = abbreviations.get(clean_word, word)
            expanded_words.append(expansion)
        
        return ' '.join(expanded_words)
    
    @staticmethod
    def extract_entities(query: str) -> Dict[str, List[str]]:
        """
        Extract potential entities from query (basic approach)
        
        Args:
            query: User query
            
        Returns:
            Dictionary with extracted entities
        """
        entities = {
            'people': [],
            'categories': [],
            'awards': [],
            'years': []
        }
        
        # Extract years
        years = re.findall(r'\b(19|20)\d{2}\b', query)
        entities['years'] = [int(y) for y in years]
        
        # Extract potential names (capitalized words)
        words = query.split()
        potential_names = [w for w in words if w and w[0].isupper() and len(w) > 2]
        entities['people'] = potential_names
        
        # Extract categories
        for category, synonyms in QueryEnhancer.CATEGORY_SYNONYMS.items():
            if any(syn in query.lower() for syn in synonyms):
                entities['categories'].append(category)
        
        return entities
    
    @staticmethod
    def enhance_query(query: str, expand: bool = True) -> str:
        """
        Enhance query for better retrieval
        
        Args:
            query: Original query
            expand: Whether to expand abbreviations
            
        Returns:
            Enhanced query
        """
        enhanced = query
        
        # Expand abbreviations
        if expand:
            enhanced = QueryEnhancer.expand_abbreviations(enhanced)
        
        logger.info(f"Original query: '{query}' -> Enhanced: '{enhanced}'")
        
        return enhanced
    
    @staticmethod
    def generate_multi_queries(query: str, num_queries: int = 3) -> List[str]:
        """
        Generate multiple query variations for better coverage
        This uses rule-based approach; can be enhanced with LLM
        
        Args:
            query: Original query
            num_queries: Number of variations to generate
            
        Returns:
            List of query variations including original
        """
        variations = [query]
        
        # Extract entities
        entities = QueryEnhancer.extract_entities(query)
        query_lower = query.lower()
        
        # Type 1: Rephrase question patterns
        if 'who won' in query_lower:
            variations.append(query.replace('won', 'received'))
            variations.append(query.replace('who won', 'list of winners for'))
        elif 'what are' in query_lower:
            variations.append(query.replace('what are', 'tell me about'))
            variations.append(query.replace('what are', 'describe'))
        elif 'tell me' in query_lower:
            variations.append(query.replace('tell me about', 'information on'))
        
        # Type 2: Add context based on categories
        if entities['categories']:
            for cat in entities['categories'][:1]:
                variations.append(f"CSA {cat} news and announcements")
        
        # Type 3: Focus on entities
        if entities['people']:
            for person in entities['people'][:1]:
                variations.append(f"achievements and awards of {person}")
                variations.append(f"{person} research and contributions")
        
        # Type 4: Temporal variations
        if any(kw in query_lower for kw in ['recent', 'latest', 'new']):
            variations.append(query.replace('recent', 'latest'))
            variations.append(f"current {query}")
        
        # Remove duplicates and limit
        unique_variations = []
        seen = set()
        for v in variations:
            if v.lower() not in seen:
                unique_variations.append(v)
                seen.add(v.lower())
                if len(unique_variations) >= num_queries:
                    break
        
        return unique_variations
    
    @staticmethod
    def rewrite_query(query: str) -> List[str]:
        """
        Generate query rewrites for better coverage
        
        Args:
            query: Original query
            
        Returns:
            List of query rewrites
        """
        rewrites = [query]
        
        # Extract entities
        entities = QueryEnhancer.extract_entities(query)
        
        # Create variations
        if entities['categories']:
            for category in entities['categories']:
                rewrite = f"{query} {category}"
                rewrites.append(rewrite)
        
        if entities['people']:
            for person in entities['people']:
                rewrite = f"Profile of {person}"
                rewrites.append(rewrite)
                
                rewrite = f"What has {person} done"
                rewrites.append(rewrite)
        
        return rewrites[:3]  # Limit to top 3 rewrites


class MetadataFilter:
    """Filter documents based on metadata"""
    
    @staticmethod
    def create_filter(
        categories: Optional[List[str]] = None,
        years: Optional[List[int]] = None,
        people: Optional[List[str]] = None,
        temporal_filter: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Create a metadata filter for vector database queries
        
        Args:
            categories: List of categories to filter by
            years: List of years to filter by
            people: List of people names to filter by
            temporal_filter: Temporal filter from query enhancement
            
        Returns:
            Filter dictionary for vector database or None
        """
        filters = {}
        
        if categories:
            filters['category'] = {'$in': categories}
        
        if years:
            filters['year'] = {'$in': years}
        
        if people:
            filters['people'] = {'$in': people}
        
        return filters if filters else None
    
    @staticmethod
    def apply_filter(documents: List[Dict], filter_dict: Optional[Dict]) -> List[Dict]:
        """
        Apply metadata filter to documents
        
        Args:
            documents: List of documents
            filter_dict: Filter dictionary
            
        Returns:
            Filtered documents
        """
        if not filter_dict:
            return documents
        
        filtered = []
        
        for doc in documents:
            metadata = doc.get('metadata', {})
            match = True
            
            for key, condition in filter_dict.items():
                meta_value = metadata.get(key)
                
                if isinstance(condition, dict):
                    if '$in' in condition:
                        if meta_value not in condition['$in']:
                            match = False
                            break
                else:
                    if meta_value != condition:
                        match = False
                        break
            
            if match:
                filtered.append(doc)
        
        return filtered
