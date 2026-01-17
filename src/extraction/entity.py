"""Entity extraction and linking for CSA News"""

from typing import List, Dict, Set, Optional, Tuple
from collections import defaultdict
from loguru import logger


class Entity:
    """Represents an entity (person, award, etc.)"""
    
    def __init__(self, name: str, entity_type: str, source_chunks: List[str] = None):
        """
        Initialize entity
        
        Args:
            name: Entity name
            entity_type: Type of entity (person, award, organization, etc.)
            source_chunks: Chunks where this entity appears
        """
        self.name = name
        self.entity_type = entity_type
        self.source_chunks = source_chunks or []
        self.related_entities: Dict[str, List[str]] = defaultdict(list)
        self.metadata: Dict = {}
    
    def add_relation(self, relation_type: str, target_entity: str) -> None:
        """Add a relation to another entity"""
        if target_entity not in self.related_entities[relation_type]:
            self.related_entities[relation_type].append(target_entity)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'name': self.name,
            'type': self.entity_type,
            'source_chunks': self.source_chunks,
            'relations': dict(self.related_entities),
            'metadata': self.metadata
        }


class EntityExtractor:
    """Extract entities from text using pattern matching and basic NER"""
    
    # Common award prefixes/patterns
    AWARD_PATTERNS = [
        'award', 'prize', 'honor', 'fellowship', 'scholarship',
        'puraskr', 'padma', 'vigyan', 'medal', 'recognition'
    ]
    
    # Academic titles and prefixes
    PERSON_PREFIXES = [
        'Prof.', 'Prof', 'Dr.', 'Dr', 'Mr.', 'Ms.', 'Mrs.',
        'Professor', 'Doctor', 'Mr', 'Ms', 'Mrs', 'Shri', 'Smt.'
    ]
    
    @staticmethod
    def extract_people(text: str) -> List[str]:
        """
        Extract person names from text
        
        Args:
            text: Text to extract from
            
        Returns:
            List of person names
        """
        people = []
        
        # Look for patterns like "Prof. Name Surname"
        import re
        
        # Pattern for titles followed by names
        pattern = r'(?:' + '|'.join(EntityExtractor.PERSON_PREFIXES) + r')\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'
        matches = re.findall(pattern, text)
        people.extend(matches)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_people = []
        for person in people:
            if person not in seen:
                seen.add(person)
                unique_people.append(person)
        
        return unique_people
    
    @staticmethod
    def extract_awards(text: str) -> List[str]:
        """
        Extract award names from text
        
        Args:
            text: Text to extract from
            
        Returns:
            List of award names
        """
        awards = []
        
        import re
        
        # Look for award patterns
        for pattern in EntityExtractor.AWARD_PATTERNS:
            # Find capitalized words near award keywords
            regex = rf'(?:{pattern})\s+(?:for\s+)?([A-Z][A-Za-z\s&-]+)'
            matches = re.findall(regex, text, re.IGNORECASE)
            awards.extend(matches)
        
        # Remove duplicates and clean
        awards = list(set(awards))
        awards = [a.strip() for a in awards if len(a.strip()) > 2]
        
        return awards
    
    @staticmethod
    def extract_organizations(text: str) -> List[str]:
        """Extract organization names"""
        organizations = []
        
        import re
        
        # Common organization patterns
        org_patterns = [
            r'\b(?:Indian Institute of Science|IISc|MIT|Stanford|Berkeley|CMU)\b',
            r'\b(?:ACM|IEEE|AAAI|ICML|NeurIPS|CVPR)\b',
            r'\b(?:CSA|Department|Laboratory|Center|Institute)\b'
        ]
        
        for pattern in org_patterns:
            matches = re.findall(pattern, text)
            organizations.extend(matches)
        
        return list(set(organizations))


class EntityGraph:
    """Build and manage entity relationships"""
    
    def __init__(self):
        """Initialize entity graph"""
        self.entities: Dict[Tuple[str, str], Entity] = {}
        self.entity_index: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        logger.info("Initialized Entity Graph")
    
    def add_entity(self, name: str, entity_type: str, source_chunks: List[str] = None) -> Entity:
        """
        Add entity to graph
        
        Args:
            name: Entity name
            entity_type: Type of entity
            source_chunks: Chunks where entity appears
            
        Returns:
            Entity object
        """
        key = (name.lower(), entity_type)
        
        if key not in self.entities:
            entity = Entity(name, entity_type, source_chunks)
            self.entities[key] = entity
            self.entity_index[name.lower()].append(key)
        else:
            entity = self.entities[key]
            if source_chunks:
                entity.source_chunks.extend(source_chunks)
        
        return entity
    
    def add_relation(self, entity1_name: str, entity1_type: str,
                    relation_type: str,
                    entity2_name: str, entity2_type: str) -> None:
        """
        Add relation between entities
        
        Args:
            entity1_name: First entity name
            entity1_type: First entity type
            relation_type: Type of relation
            entity2_name: Second entity name
            entity2_type: Second entity type
        """
        entity1 = self.add_entity(entity1_name, entity1_type)
        entity2 = self.add_entity(entity2_name, entity2_type)
        
        entity1.add_relation(relation_type, entity2_name)
        entity2.add_relation(f"inverse_{relation_type}", entity1_name)
    
    def get_entity_profile(self, entity_name: str) -> Optional[Dict]:
        """
        Get comprehensive profile of an entity
        
        Args:
            entity_name: Name of entity
            
        Returns:
            Entity profile dictionary or None
        """
        keys = self.entity_index.get(entity_name.lower(), [])
        
        if not keys:
            return None
        
        # Return first match (main entity)
        entity = self.entities[keys[0]]
        profile = {
            'name': entity.name,
            'type': entity.entity_type,
            'relations': dict(entity.related_entities),
            'source_chunks': entity.source_chunks,
            'metadata': entity.metadata
        }
        
        return profile
    
    def search_entities(self, query: str, entity_type: Optional[str] = None) -> List[Dict]:
        """
        Search for entities
        
        Args:
            query: Search query
            entity_type: Filter by entity type
            
        Returns:
            List of matching entities
        """
        matches = []
        query_lower = query.lower()
        
        for (name, etype), entity in self.entities.items():
            if entity_type and etype != entity_type:
                continue
            
            if query_lower in name or name in query_lower:
                matches.append(entity.to_dict())
        
        return matches
    
    def build_from_chunks(self, chunks: List[Dict]) -> None:
        """
        Build entity graph from chunks
        
        Args:
            chunks: List of chunks with metadata
        """
        extractor = EntityExtractor()
        
        for chunk in chunks:
            content = chunk.get('content', '')
            chunk_id = chunk.get('chunk_id', '')
            metadata = chunk.get('metadata', {})
            
            # Extract entities
            people = extractor.extract_people(content)
            awards = extractor.extract_awards(content)
            orgs = extractor.extract_organizations(content)
            
            # Add to graph
            for person in people:
                self.add_entity(person, 'person', [chunk_id])
            
            for award in awards:
                self.add_entity(award, 'award', [chunk_id])
            
            for org in orgs:
                self.add_entity(org, 'organization', [chunk_id])
            
            # Create relations
            for person in people:
                for award in awards:
                    self.add_relation(person, 'person', 'received', award, 'award')
                for org in orgs:
                    self.add_relation(person, 'person', 'affiliated_with', org, 'organization')
        
        logger.info(f"Built entity graph with {len(self.entities)} entities")
    
    def to_dict(self) -> Dict:
        """Convert entity graph to dictionary"""
        return {
            entity_key: entity.to_dict()
            for entity_key, entity in self.entities.items()
        }
    
    def get_stats(self) -> Dict:
        """Get statistics about the entity graph"""
        by_type = defaultdict(int)
        
        for (name, etype), entity in self.entities.items():
            by_type[etype] += 1
        
        return {
            'total_entities': len(self.entities),
            'by_type': dict(by_type),
            'total_relations': sum(
                len(rels) for entity in self.entities.values()
                for rels in entity.related_entities.values()
            )
        }
