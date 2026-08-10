import sqlite3
import hashlib
import json
import os
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

class QueryCache:
    """Cache for SQL query results using SQLite for fast retrieval."""
    
    def __init__(self, cache_db_path: str = 'data/output/query_cache.db'):
        self.cache_db_path = cache_db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize the cache database if it doesn't exist."""
        os.makedirs(os.path.dirname(self.cache_db_path) or '.', exist_ok=True)
        
        with sqlite3.connect(self.cache_db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS query_cache (
                    query_hash TEXT PRIMARY KEY,
                    query_text TEXT UNIQUE NOT NULL,
                    result TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_query_hash ON query_cache(query_hash)')
            conn.commit()
    
    @staticmethod
    def _get_query_hash(query: str) -> str:
        """Generate a hash for the SQL query."""
        return hashlib.md5(query.strip().encode()).hexdigest()
    
    def get(self, query: str) -> Optional[Any]:
        """
        Retrieve cached result for a query.
        
        Args:
            query: SQL query string
            
        Returns:
            Cached result or None if not found
        """
        query_hash = self._get_query_hash(query)
        
        try:
            with sqlite3.connect(self.cache_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    'SELECT result FROM query_cache WHERE query_hash = ?',
                    (query_hash,)
                )
                row = cursor.fetchone()
                
                if row:
                    logger.debug(f"Cache hit for query hash: {query_hash}")
                    result_json = row[0]
                    return json.loads(result_json)
                else:
                    logger.debug(f"Cache miss for query hash: {query_hash}")
                    return None
        except sqlite3.Error as e:
            logger.error(f"Database error retrieving cache: {e}")
            return None
    
    def set(self, query: str, result: Any) -> bool:
        """
        Store query result in cache.
        
        Args:
            query: SQL query string
            result: Result to cache (will be JSON serialized)
            
        Returns:
            True if successful, False otherwise
        """
        query_hash = self._get_query_hash(query)
        
        try:
            result_json = json.dumps(result, default=str)
            
            with sqlite3.connect(self.cache_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    '''INSERT OR REPLACE INTO query_cache 
                       (query_hash, query_text, result) 
                       VALUES (?, ?, ?)''',
                    (query_hash, query.strip(), result_json)
                )
                conn.commit()
                logger.debug(f"Cached result for query hash: {query_hash}")
                return True
        except sqlite3.Error as e:
            logger.error(f"Database error caching result: {e}")
            return False
    
    def clear(self):
        """Clear all cached queries."""
        try:
            with sqlite3.connect(self.cache_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('DELETE FROM query_cache')
                conn.commit()
                logger.info("Query cache cleared")
        except sqlite3.Error as e:
            logger.error(f"Database error clearing cache: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        try:
            with sqlite3.connect(self.cache_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT COUNT(*) FROM query_cache')
                count = cursor.fetchone()[0]
                
                return {
                    'total_cached_queries': count,
                    'cache_db_path': self.cache_db_path,
                    'cache_db_size_mb': os.path.getsize(self.cache_db_path) / (1024 * 1024)
                }
        except sqlite3.Error as e:
            logger.error(f"Database error getting stats: {e}")
            return {}
