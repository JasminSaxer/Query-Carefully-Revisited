"""
SQLite database management for storing and retrieving experiment results.
Allows tracking of queries, results, and errors for easy debugging and re-running.
"""

import sqlite3
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


class ResultDatabase:
    """Manages SQLite database for storing experiment results."""
    
    def __init__(self, db_path: str):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        """Initialize database schema if it doesn't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create results table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                model TEXT NOT NULL,
                experiment_name TEXT NOT NULL,
                sql_query TEXT,
                lm_response TEXT,
                db_error TEXT,
                has_error BOOLEAN DEFAULT 0,
                res_bool BOOLEAN,
                res_reason TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                total_time INTEGER,
                UNIQUE(question_id, model, experiment_name)
            )
        ''')
        
        # Create index for faster queries
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_experiment_model 
            ON results(experiment_name, model)
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_has_error 
            ON results(has_error)
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_question_id 
            ON results(question_id)
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"Database initialized at {self.db_path}")
    
    def save_result(self, 
                   question_id: str,
                   question: str,
                   model: str,
                   experiment_name: str,
                   sql_query: Optional[str] = None,
                   lm_response: Optional[str] = None,
                   db_error: Optional[str] = None,
                   total_time: Optional[int] = None) -> int:
        """
        Save or update a result in the database.
        
        Args:
            question_id: Unique identifier for the question
            question: The actual question text
            model: Model name used
            experiment_name: Name of the experiment
            sql_query: Generated SQL query
            lm_response: LLM response text
            db_error: Error message if any
            total_time: Total time taken for the operation
        Returns:
            Row ID of the inserted/updated result
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            has_error = 1 if db_error else 0
            
            # Use INSERT OR REPLACE for upsert behavior
            cursor.execute('''
                INSERT OR REPLACE INTO results 
                (question_id, question, model, experiment_name, sql_query, 
                 lm_response, db_error, has_error, updated_at, total_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?)
            ''', (
                question_id,
                question,
                model,
                experiment_name,
                sql_query,
                lm_response,
                db_error,
                has_error, 
                total_time
            ))
            
            conn.commit()
            row_id = cursor.lastrowid
            logger.debug(f"Saved result for question {question_id} (row_id: {row_id})")
            return row_id
            
        except Exception as e:
            logger.error(f"Error saving result: {e}")
            raise
        finally:
            conn.close()
    
    def get_failed_questions(self, 
                           experiment_name: str, 
                           model: str) -> List[Dict[str, Any]]:
        """
        Get all questions with database errors for an experiment/model combination.
        
        Args:
            experiment_name: Name of the experiment
            model: Model name
            
        Returns:
            List of failed question records
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                SELECT * FROM results
                WHERE experiment_name = ? AND model = ? AND has_error = 1
                ORDER BY created_at DESC
            ''', (experiment_name, model))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
            
        finally:
            conn.close()
    
    def get_result(self, 
                   question_id: str,
                   model: str,
                   experiment_name: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific result.
        
        Args:
            question_id: Unique identifier for the question
            model: Model name
            experiment_name: Experiment name
            
        Returns:
            Result record or None if not found
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                SELECT * FROM results
                WHERE question_id = ? AND model = ? AND experiment_name = ?
            ''', (question_id, model, experiment_name))
            
            row = cursor.fetchone()
            return dict(row) if row else None
            
        finally:
            conn.close()
    
    def has_complete_result(self,
                           question_id: str,
                           model: str,
                           experiment_name: str, 
                           sql_query_not_null: bool) -> bool:
        """
        Check if a result exists AND is complete (sql_query is not NULL).
        
        Args:
            question_id: Unique identifier for the question
            model: Model name
            experiment_name: Experiment name
            sql_query_not_null: Whether to check if sql_query is not NULL
            
        Returns:
            True if a complete result exists, False if missing or incomplete
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # AND sql_query IS NOT NULL
            if sql_query_not_null:
                query = '''
                SELECT 1 FROM results
                WHERE question_id = ? AND model = ? AND experiment_name = ?
                AND sql_query IS NOT NULL
                LIMIT 1
                '''
            else:
                query='''
                SELECT 1 FROM results
                WHERE question_id = ? AND model = ? AND experiment_name = ?
                LIMIT 1
                '''
                
            cursor.execute(query, (question_id, model, experiment_name))
            
            return cursor.fetchone() is not None
            
        finally:
            conn.close()
    
    def get_last_processed_question(self,
                                   experiment_name: str,
                                   model: str) -> Optional[str]:
        """
        Get the last processed question for resuming interrupted runs.
        
        Args:
            experiment_name: Name of the experiment
            model: Model name
            
        Returns:
            Question text of the last processed question, or None if none exist
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                SELECT question FROM results
                WHERE experiment_name = ? AND model = ?
                ORDER BY created_at DESC LIMIT 1
            ''', (experiment_name, model))
            
            row = cursor.fetchone()
            return row[0] if row else None
            
        finally:
            conn.close()
    
    def get_results_summary(self, 
                           experiment_name: str,
                           model: str) -> Dict[str, Any]:
        """
        Get summary statistics for an experiment/model combination.
        
        Args:
            experiment_name: Name of the experiment
            model: Model name
            
        Returns:
            Dictionary with summary statistics
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN has_error = 0 THEN 1 ELSE 0 END) as successful,
                    SUM(CASE WHEN has_error = 1 THEN 1 ELSE 0 END) as failed
                FROM results
                WHERE experiment_name = ? AND model = ?
            ''', (experiment_name, model))
            
            row = cursor.fetchone()
            if row:
                return {
                    'total': row[0],
                    'successful': row[1],
                    'failed': row[2]
                }
            return {'total': 0, 'successful': 0, 'failed': 0}
            
        finally:
            conn.close()
    
    def clear_results(self,
                     experiment_name: str,
                     model: str):
        """
        Clear all results for an experiment/model combination (useful for restarting).
        
        Args:
            experiment_name: Name of the experiment
            model: Model name
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                DELETE FROM results
                WHERE experiment_name = ? AND model = ?
            ''', (experiment_name, model))
            
            conn.commit()
            logger.info(f"Cleared results for {experiment_name} / {model}")
            
        finally:
            conn.close()
    
    def save_evaluation_result(self,
                              question_id: str,
                              model: str,
                              experiment_name: str,
                              res_bool: bool,
                              res_reason: str) -> None:
        """
        Save evaluation results (res_bool and res_reason) for a question.
        
        Args:
            question_id: Unique identifier for the question
            model: Model name
            experiment_name: Experiment name
            res_bool: Boolean result (True/False)
            res_reason: Reason for the result
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                UPDATE results
                SET res_bool = ?, res_reason = ?, updated_at = CURRENT_TIMESTAMP
                WHERE question_id = ? AND model = ? AND experiment_name = ?
            ''', (res_bool, res_reason, question_id, model, experiment_name))
            
            conn.commit()
            logger.debug(f"Saved evaluation result for question {question_id}: {res_reason}")
            
        except Exception as e:
            logger.error(f"Error saving evaluation result: {e}")
            raise
        finally:
            conn.close()
    
    def get_all_results(self, experiment_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get all results, optionally filtered by experiment name.
        
        Args:
            experiment_name: Optional experiment name filter
            
        Returns:
            List of result records
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        try:
            if experiment_name:
                cursor.execute('''
                    SELECT * FROM results
                    WHERE experiment_name = ?
                    ORDER BY created_at ASC
                ''', (experiment_name,))
            else:
                cursor.execute('''
                    SELECT * FROM results
                    ORDER BY created_at ASC
                ''')
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
            
        finally:
            conn.close()
    
    def close(self):
        """Close database connection."""
        pass  # SQLite connections are closed automatically


def get_result_db(experiment_name: str, model: str) -> ResultDatabase:
    """
    Convenience function to get a database instance for an experiment/model.
    
    Args:
        experiment_name: Name of the experiment
        model: Model name
        
    Returns:
        ResultDatabase instance
    """
    model_str = model.replace('/', '_')
    db_path = f'data/output/{model_str}/{experiment_name}.db'
    return ResultDatabase(db_path)
