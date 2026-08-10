"""
Evaluation module for per-SQL-query assessment using db_cache.
This module evaluates predictions based on individual SQL queries and retrieves
database results from the QueryCache instead of inline db_result fields.
"""

import gzip
import json
import pandas as pd
import re
from tqdm import tqdm
import warnings
import ast
import sys
import sqlite3
import logging
from pathlib import Path
from collections import Counter

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from query_cache import QueryCache

warnings.filterwarnings("ignore", category=FutureWarning)


class SQLQueryEvaluator:
    """Evaluator for SQL queries using cached database results."""
    
    def __init__(self, cache_db_path: str = 'data/output/oncomx/query_cache.db', results_db_path: str = None, skip_cache: bool = False):
        """
        Initialize the SQL query evaluator.
        
        Args:
            cache_db_path: Path to the query cache database
            results_db_path: Path to the results database (to store evaluation results)
            skip_cache: If True, skip database result lookup (memory efficient)
        """
        self.cache = None if skip_cache else QueryCache(cache_db_path)
        self.skip_cache = skip_cache
        self.results_db_path = results_db_path
        self.evaluation_results = {}
        
        # Ensure evaluation columns exist in results table if we have a results_db_path
        if results_db_path:
            self._ensure_evaluation_columns()
    
    def _ensure_evaluation_columns(self):
        """Ensure that evaluation columns exist in the results table."""
        try:
            conn = sqlite3.connect(self.results_db_path)
            cursor = conn.cursor()
            
            # Add evaluation columns if they don't exist
            cursor.execute("PRAGMA table_info(results)")
            columns = {row[1] for row in cursor.fetchall()}
            
            columns_to_add = {
                'res_bool': 'BOOLEAN DEFAULT 0',
                'res_reason': 'TEXT'
            }
            
            for col_name, col_def in columns_to_add.items():
                if col_name not in columns:
                    try:
                        cursor.execute(f'ALTER TABLE results ADD COLUMN {col_name} {col_def}')
                        logger.info(f"  ✓ Added column: {col_name}")
                    except sqlite3.OperationalError:
                        pass  # Column might already exist
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning(f"Could not ensure evaluation columns: {e}")
    
    def _store_result_to_db(self, db_id: int, res_bool: bool, res_reason: str):
        """Store evaluation result directly to database."""
        if not self.results_db_path:
            return
        
        try:
            conn = sqlite3.connect(self.results_db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE results
                SET res_bool = ?,
                    res_reason = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            ''', (
                1 if res_bool else 0,
                res_reason,
                db_id
            ))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning(f"Could not store result to DB for id {db_id}: {e}")
    
    def clear_evaluation_results(self) -> bool:
        """
        Clear all evaluation results from the database to start fresh.
        Sets res_bool and res_reason to NULL.
        
        Returns:
            True if successful, False otherwise
        """
        if not self.results_db_path:
            logger.warning("No results database path configured")
            return False
        
        try:
            conn = sqlite3.connect(self.results_db_path)
            cursor = conn.cursor()
            
            # Clear all evaluation columns
            cursor.execute('''
                UPDATE results 
                SET res_bool = NULL, 
                    res_reason = NULL,
                    updated_at = CURRENT_TIMESTAMP
            ''')
            
            affected_rows = cursor.rowcount
            conn.commit()
            conn.close()
            
            logger.info(f"✅ Cleared evaluation results for {affected_rows} rows")
            return True
        
        except Exception as e:
            logger.error(f"❌ Error clearing evaluation results: {e}")
            return False
    
    @staticmethod
    def normalize_sql(query: str) -> str:
        """
        Normalize SQL query for comparison.
        
        Args:
            query: SQL query string
            
        Returns:
            Normalized SQL query (lowercase, trimmed whitespace)
        """
        query = query.strip(';')
        query = re.sub(r'\s+', ' ', query).lower()
        return query
    
    @staticmethod
    def exact_match_sql(pred_sql: str, gold_sql: str) -> bool:
        """
        Check if two SQL queries match exactly after normalization.
        
        Args:
            pred_sql: Predicted SQL query
            gold_sql: Gold standard SQL query
            
        Returns:
            True if queries match exactly
        """
        pred = SQLQueryEvaluator.normalize_sql(pred_sql)
        gold = SQLQueryEvaluator.normalize_sql(gold_sql)
        return pred == gold
    
    @staticmethod
    def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize dataframe for comparison.
        
        Args:
            df: Input dataframe
            
        Returns:
            Normalized dataframe with numeric conversion
        """
        if not isinstance(df, pd.DataFrame):
            return df
        
        df = df.copy()

        def _to_numeric_ignore(col):
            converted = pd.to_numeric(col, errors='coerce')
            return converted if converted.notna().all() else col

        df = df.apply(_to_numeric_ignore)
        return df
    
    @staticmethod
    def compare_results(gold_df: pd.DataFrame, pred_df: pd.DataFrame) -> tuple:
        """
        Compare two dataframes for equality.
        
        Args:
            gold_df: Gold standard dataframe
            pred_df: Predicted dataframe
            
        Returns:
            Tuple of (is_match: bool, match_reason: str)
        """
        # Normalize both dataframes
        gold_df = SQLQueryEvaluator.normalize_dataframe(gold_df)
        pred_df = SQLQueryEvaluator.normalize_dataframe(pred_df)
        
        # Exact match
        if gold_df.equals(pred_df):
            return True, "exact_match"
        
        # Match after sorting
        if (gold_df.sort_values(by=gold_df.columns.tolist()).reset_index(drop=True)
            .equals(pred_df.sort_values(by=pred_df.columns.tolist()).reset_index(drop=True))):
            return True, "match_with_sort"
        
        # Match ignoring column names
        if gold_df.values.tolist() == pred_df.values.tolist():
            return True, "match_ignoring_column_names"
        
        # Match ignoring id column
        if (gold_df.drop(columns=['id'], errors='ignore').equals(
            pred_df.drop(columns=['id'], errors='ignore'))):
            return True, "match_ignoring_id_column"
        
        # Different lengths
        if len(gold_df) != len(pred_df):
            return False, f"length_mismatch (gold: {len(gold_df)}, pred: {len(pred_df)})"
        
        # Different columns
        print(f"Gold columns: {set(gold_df.columns)}, Pred columns: {set(pred_df.columns)}")
        if set(gold_df.columns) != set(pred_df.columns):
            return False, f"column_mismatch (gold: {set(gold_df.columns)}, pred: {set(pred_df.columns)})"
        
        return False, "result_mismatch"
    
    def evaluate_sql_query(self, pred_sql: str, gold_sql: str, 
                          gold_result: list, pred_result: list, verbose: bool = False) -> tuple:
        """
        Evaluate a single SQL query using the execution_result logic.
        
        First checks if SQL queries match exactly. If they do, returns immediately.
        Otherwise, compares the execution results.
        
        Args:
            pred_sql: Predicted SQL query
            gold_sql: Gold standard SQL query
            gold_result: Gold standard result from database
            pred_result: Predicted result from database
            verbose: Whether to print debug information
            
        Returns:
            Tuple of (res_bool: bool, res_reason: str)
        """
        try:
            
            # check again just for missing before...
            if 'unanswerable' in pred_sql.lower():
                return False, 'question unanswerable'
            
            # First, check SQL exact match
            if self.exact_match_sql(pred_sql, gold_sql):
                return True, 'sql exact match'
            
            # If SQL doesn't match, compare execution results
            # Ensure gold_result and pred_result are lists of dicts or lists
            if not isinstance(gold_result, (list, tuple)):
                gold_result = [gold_result]
            if not isinstance(pred_result, (list, tuple)):
                pred_result = [pred_result]
            
            # Handle empty results
            if pred_result == '' or pred_result is None:
                pred_result = []
            
            # Convert to dataframes and normalize
            def _to_numeric_ignore(col):
                converted = pd.to_numeric(col, errors='coerce')
                return converted if converted.notna().all() else col

            gold_df = pd.DataFrame(gold_result)
            gold_df = gold_df.apply(_to_numeric_ignore)

            pred_df = pd.DataFrame(pred_result)
            pred_df = pred_df.apply(_to_numeric_ignore)
            
            # Cap pred_result at 10000 if needed
            if len(pred_df) >= 10000:
                if len(gold_df.columns) > 0 and len(pred_df.columns) > 0:
                    if pred_df.columns[0] not in gold_df.columns:
                        gold_df = gold_df.sort_values(by=gold_df.columns[0])
                    else:
                        gold_df = gold_df.sort_values(by=pred_df.columns[0])
                gold_df = gold_df.head(10000)
            
            # Compare results with various strategies
            if gold_df.equals(pred_df):
                return True, 'result exact match'
            
            # Match after sorting - only if we have columns to sort by
            try:
                if len(gold_df.columns) > 0 and len(pred_df.columns) > 0:
                    # Only sort by columns that have hashable values
                    try:
                        gold_sorted = gold_df.sort_values(by=list(str(c) for c in gold_df.columns)).reset_index(drop=True)
                        pred_sorted = pred_df.sort_values(by=list(str(c) for c in pred_df.columns)).reset_index(drop=True)
                        if gold_sorted.equals(pred_sorted):
                            return True, 'result exact match'
                    except (TypeError, KeyError):
                        # Columns contain unhashable types (like lists), skip sorting comparison
                        pass
            except Exception as e:
                print(f"Warning: Could not sort for comparison: {e}")
            
            # Match ignoring column names
            if gold_df.values.tolist() == pred_df.values.tolist():
                return True, 'correct (ignoring column names)'
            
            # Match ignoring id column
            if (gold_df.drop(columns=['id'], errors='ignore').equals(
                pred_df.drop(columns=['id'], errors='ignore'))):
                return True, 'correct (ignoring id column)'
            # No match - all return 'incorrect result'
            
            return False, 'incorrect result'
        
        except Exception as e:
            if verbose:
                print(f"Error during evaluation: {e}")
            return False, f'evaluation_error: {str(e)}'
    
    def evaluate_from_jsonl(self, pred_path: str, gold_path: str = 'data/output/oncomx/dev_with_dbres.jsonl.gz',
                           verbose: bool = False, skip_questions: list = None) -> dict:
        """
        Evaluate predictions from JSONL file using cached database results.
        
        Args:
            pred_path: Path to predictions file (JSONL or JSONL.GZ)
            gold_path: Path to gold standard file (JSONL or JSONL.GZ)
            verbose: Whether to print debug information
            skip_questions: List of question indices to skip (e.g., [98])
            
        Returns:
            Dictionary mapping SQL query hashes to evaluation results
        """
        skip_questions = skip_questions or []
        results = {}
        query_counter = Counter()  # Track unique SQL queries
        
        logger.info(f"📂 Loading predictions from: {pred_path}")
        
        # Validate file format
        if pred_path.endswith('.db') or pred_path.endswith('.sqlite'):
            raise ValueError(f"Error: {pred_path} appears to be a database file (.db/.sqlite), not a JSONL file. "
                           "Please provide a JSONL or JSONL.GZ file with predictions.")
        
        # Open files with error handling
        try:
            if pred_path.endswith('.gz'):
                pred_file = gzip.open(pred_path, 'rt', encoding='utf-8')
            else:
                pred_file = open(pred_path, 'rt', encoding='utf-8')
        except UnicodeDecodeError as e:
            raise ValueError(f"Error: Could not decode {pred_path} as UTF-8 text. "
                           "Make sure it's a valid JSONL or JSONL.GZ file, not a binary file.") from e
        
        try:
            if gold_path.endswith('.gz'):
                gold_file = gzip.open(gold_path, 'rt', encoding='utf-8')
            else:
                gold_file = open(gold_path, 'rt', encoding='utf-8')
        except UnicodeDecodeError as e:
            pred_file.close()
            raise ValueError(f"Error: Could not decode {gold_path} as UTF-8 text. "
                           "Make sure it's a valid JSONL or JSONL.GZ file, not a binary file.") from e
        
        try:
            # Count total lines with error handling
            try:
                if pred_path.endswith('.gz'):
                    with gzip.open(pred_path, 'rt', encoding='utf-8') as f:
                        total_lines = sum(1 for _ in f)
                else:
                    with open(pred_path, 'rt', encoding='utf-8') as f:
                        total_lines = sum(1 for _ in f)
            except UnicodeDecodeError as e:
                raise ValueError(f"Error: Could not decode {pred_path} as UTF-8 text. "
                               "Make sure it's a valid JSONL or JSONL.GZ file, not a binary file.") from e
            
            logger.info(f"📊 Found {total_lines} predictions in file")
            
            # Track statistics
            unique_queries = set()
            
            for i in tqdm(range(total_lines), desc="⏳ Evaluating JSONL predictions", unit=" queries"):
                try:
                    # Skip specified questions
                    if i in skip_questions:
                        if verbose:
                            logger.info(f"⏭️  Skipping question {i} (in skip list)")
                        pred_file.readline()
                        gold_file.readline()
                        continue
                    
                    pred_line = pred_file.readline()
                    gold_line = gold_file.readline()
                    
                    if not pred_line or not gold_line:
                        break
                    
                    try:
                        pred = json.loads(pred_line)
                        gold = json.loads(gold_line)
                    except json.JSONDecodeError as e:
                        if verbose:
                            print(f"Warning: Invalid JSON at line {i}: {e}")
                        continue
                    
                    if not pred or not gold:
                        continue
                    
                    # Extract SQL queries
                    pred_sql = pred.get('sql', pred.get('sql_model', ''))
                    gold_sql = gold.get('query', '')
                    gold_result = gold.get('db_result', [])
                    
                    # Track unique queries
                    if pred_sql:
                        unique_queries.add(pred_sql)
                        normalized = self.normalize_sql(pred_sql)
                        query_counter[normalized] += 1
                    
                    # Skip if no SQL
                    if not pred_sql or not gold_sql:
                        continue
                    
                    # Evaluate
                    eval_result = self.evaluate_sql_query(
                        pred_sql, gold_sql, gold_result, verbose=verbose
                    )
                    
                    # Use a unique key combining question and SQL
                    query_key = f"{pred.get('question', '')[:50]}_{i}"
                    results[query_key] = {
                        'question_index': i,
                        'question': pred.get('question', ''),
                        'pred_sql': pred_sql,
                        'gold_sql': gold_sql,
                        'evaluation': eval_result
                    }
                
                except Exception as e:
                    if verbose:
                        print(f"Error processing line {i}: {e}")
                    continue
        
        except ValueError as e:
            # Re-raise ValueError for file format issues
            raise
        except Exception as e:
            logger.error(f"❌ Unexpected error during evaluation: {e}")
            raise
        
        finally:
            pred_file.close()
            gold_file.close()
        
        # Log summary
        logger.info(f"\n✅ JSONL Evaluation Complete!")
        logger.info(f"  📊 Total predictions: {total_lines}")
        logger.info(f"  ✓ Evaluated results: {len(results)}")
        logger.info(f"  🔍 Unique SQL queries: {len(unique_queries)}")
        
        
        self.evaluation_results = results
        return results
    
    def evaluate_from_database(self, results_db_path: str, 
                              gold_path: str = 'data/output/oncomx/dev_with_dbres.jsonl.gz',
                              verbose: bool = False, skip_questions: list = None,
                              max_result_size_mb: float = None) -> dict:
        """
        Evaluate predictions stored in a SQLite results database using cached database results.
        Matches questions by question_id - the line number in the JSONL file.
        
        Args:
            results_db_path: Path to SQLite results database (results.db)
            gold_path: Path to gold standard file (JSONL or JSONL.GZ)
            verbose: Whether to print debug information
            skip_questions: List of question indices to skip (e.g., [98])
            max_result_size_mb: Skip questions with db_result larger than this (in MB). If None, no limit.
            
        Returns:
            Dictionary mapping prediction IDs to evaluation results
        """
        skip_questions = skip_questions or []
        results = {}
        query_counter = Counter()  # Track unique SQL queries
        
        logger.info(f"📂 Loading predictions from: {results_db_path}")
        
        # Connect to results database
        try:
            results_conn = sqlite3.connect(results_db_path)
            results_conn.row_factory = sqlite3.Row  # Access columns by name
            results_cursor = results_conn.cursor()
            
            # Count rows
            results_cursor.execute('SELECT COUNT(*) FROM results')
            total_rows = results_cursor.fetchone()[0]
            logger.info(f"📊 Found {total_rows} predictions in database")
            
            # Fetch all predictions sorted by question_id for efficient matching
            results_cursor.execute('SELECT * FROM results ORDER BY question_id ASC')
            pred_rows = results_cursor.fetchall()
        
        except sqlite3.Error as e:
            logger.error(f"❌ Database error: {e}")
            raise ValueError(f"Error reading from {results_db_path}: {e}")
        finally:
            results_conn.close()
        
        logger.info(f"📂 Opening gold standard from: {gold_path}")
        
        # Open gold standard file for line-by-line reading (memory efficient)
        try:
            if gold_path.endswith('.gz'):
                gold_file = gzip.open(gold_path, 'rt', encoding='utf-8')
                file_generator = enumerate(gold_file)
            elif gold_path.endswith('.pkl'):
                gold_file = pd.read_pickle(gold_path)
                file_generator = gold_file.iterrows()
            else:
                gold_file = open(gold_path, 'rt', encoding='utf-8')
                file_generator = enumerate(gold_file)
                
        except Exception as e:
            logger.error(f"❌ Error opening gold standard file: {e}")
            raise ValueError(f"Error reading gold standard file {gold_path}: {e}")
        
        # Track statistics
        matched_questions = 0
        skipped_no_sql = 0
        skipped_no_match = 0
        unique_queries = set()
        
        logger.info(f"🔍 Evaluating predictions (matching by question_id)...")
        
        # Create a mapping of question_id to predictions for efficient lookup
        pred_by_qid = {}
        for pred_row in pred_rows:
            qid = pred_row['question_id']
            if qid not in pred_by_qid:
                pred_by_qid[qid] = []
            pred_by_qid[qid].append(pred_row)
        
        # Process gold file line by line, matching with predictions by line number
        pbar = tqdm(desc="⏳ Evaluating SQL queries", unit=" questions")
        skipped_large_results = 0
        for line_num, gold_line in file_generator:
            try:
                # Log current question index periodically
             
                # logger.info(f"📍 Currently processing question index: {line_num}")
                
                # Skip specified questions
                if line_num in skip_questions:
                    if verbose:
                        pbar.write(f"⏭️  Skipping question {line_num} (in skip list)")
                    continue
                
                # Parse gold data
                if not isinstance(gold_line, pd.Series):
                    try:
                        gold_data = json.loads(gold_line)
                    except json.JSONDecodeError as e:
                        if verbose:
                            pbar.write(f"⚠️  Skipping line {line_num}: Invalid JSON")
                        continue
                else:
                    gold_data = gold_line.to_dict()
                    
                gold_sql = gold_data.get('query', '')
                gold_result = gold_data.get('db_result', [])
                gold_query = gold_data.get('question', '')
                
                # Check result size if limit is set
                if max_result_size_mb is not None:
                    result_size_mb = len(json.dumps(gold_result)) / (1024 * 1024)
                    if result_size_mb > max_result_size_mb:
                        if verbose:
                            pbar.write(f"⚠️  Skipping line {line_num}: Result too large ({result_size_mb:.2f}MB > {max_result_size_mb}MB)")
                        skipped_large_results += 1
                        continue
                
                # Find predictions with matching question_id (question_id should match line_num)
                if line_num not in pred_by_qid:
                    continue
                
                pbar.update(1)
                pbar.set_description(f"⏳ Evaluating Q{line_num} ({matched_questions} matched, {len(unique_queries)} unique queries)")
                
                # Evaluate all predictions for this question
                for pred_row in pred_by_qid[line_num]:
                    try:
                        pred_sql = pred_row['sql_query']
                        question = pred_row['question']
                        db_id = pred_row['id']
                        
                        db_error = pred_row['has_error']
                        if pred_sql is None or pred_sql == '' or not pred_sql:
                            res_bool = False
                            res_reason = 'no SQL returned'
                        elif db_error:
                            res_bool = False
                            res_reason = 'db error'
                        
                        # if pred sql is unanserable quesiton 
                        elif pred_sql == 'unanswerable question':    
                            res_bool = False
                            res_reason = 'question unanswerable'
                        
                        # check sql query and result
                        else:
                                                    
                            # check if query is equal to pred query 
                            if gold_query != question:
                                pbar.write(f"⚠️  Skipping prediction ID {db_id}: Question text does not match gold standard (pred: '{question[:30]}...', gold: '{gold_query[:30]}...')")
                                continue
                    
                            # Track unique queries
                            if pred_sql:
                                unique_queries.add(pred_sql)
                                normalized = self.normalize_sql(pred_sql)
                                query_counter[normalized] += 1
                            
                            # Skip if no SQL
                            if not pred_sql:
                                skipped_no_sql += 1
                                if verbose:
                                    pbar.write(f"⚠️  Skipping row {db_id}: Missing SQL, {pred_sql}")
                                continue
                            
                            # Check if result already exists (but re-evaluate rows that previously
                            # failed with an evaluation_error, e.g. due to a bug in the evaluator)
                            already_evaluated = (
                                pred_row['res_bool'] is not None or pred_row['res_reason'] is not None
                            )
                            previously_errored = (
                                pred_row['res_reason'] is not None
                                and pred_row['res_reason'].startswith('evaluation_error')
                            )
                            if already_evaluated and not previously_errored:
                                if verbose:
                                    pbar.write(f"⏭️  Skipping row {db_id}: Already evaluated")
                                matched_questions += 1
                                continue
                            
                            matched_questions += 1
                            
                            
                            # check for sql exact match first, if match then no need to get db result and directly return correct
                            if self.exact_match_sql(pred_sql, gold_sql):
                                res_bool = True
                                res_reason = 'sql exact match'
                                
                            else:
                                # Get predicted result from cache
                                pred_result = []
                                if not self.skip_cache and self.cache is not None:
                                    try:
                                        cached_result = self.cache.get(pred_sql)
                                        if cached_result is not None:
                                            # Handle different result formats
                                            if isinstance(cached_result, dict) and 'result_10000' in cached_result:
                                                pred_result = cached_result['result_10000']
                                            elif isinstance(cached_result, dict) and 'result' in cached_result:
                                                pred_result = cached_result['result']
                                            else:
                                                pred_result = cached_result
                                                
                                    except Exception as e:
                                        if verbose:
                                            pbar.write(f"⚠️  Could not get cached result for {db_id}: {e}")
                                        pred_result = []
                                
                                # Evaluate
                                logging.debug(f"Evaluating prediction ID {db_id} for question index {line_num}")
                                logging.debug(f"  Question: {question}")
                                logging.debug(f"  Pred SQL: {pred_sql}")
                                logging.debug(f"  Gold SQL: {gold_sql}")
                                
                                
                                
                                res_bool, res_reason = self.evaluate_sql_query(
                                    pred_sql, gold_sql, gold_result, pred_result, verbose=verbose
                                )
    
                        # Store result with unique key
                        result_key = f"{db_id}_{question[:30]}"
                        results[result_key] = {
                            'db_id': db_id,
                            'question_id': pred_row['question_id'],
                            'question': question,
                            'model': pred_row['model'],
                            'experiment_name': pred_row['experiment_name'],
                            'pred_sql': pred_sql,
                            'gold_sql': gold_sql,
                            'res_bool': res_bool,
                            'res_reason': res_reason,
                            'has_error': pred_row['has_error'],
                            'db_error': pred_row['db_error']
                        }
                        
                        # Store result directly to database
                        self._store_result_to_db(db_id, res_bool, res_reason)
                    
                    except Exception as e:
                        if verbose:
                            pbar.write(f"❌ Error processing prediction {pred_row['id']}: {e}")
                        continue
            
            except Exception as e:
                if verbose:
                    pbar.write(f"❌ Error at line {line_num}: {e}")
                continue
        
        pbar.close()
        
        if not gold_path.endswith('.pkl'):
            gold_file.close()
        
        # Log summary statistics
        logger.info(f"\n✅ Evaluation Complete!")
        logger.info(f"  📊 Total predictions: {total_rows}")
        logger.info(f"  ✓ Matched with gold standard: {matched_questions}")
        logger.info(f"  ⚠️  Skipped (no SQL): {skipped_no_sql}")
        if max_result_size_mb is not None:
            logger.info(f"  ⚠️  Skipped (result too large): {skipped_large_results}")
        logger.info(f"  🔍 Unique SQL queries: {len(unique_queries)}")
        logger.info(f"  📈 Evaluated results: {len(results)}")
        
        
        self.evaluation_results = results
        return results
    
    def get_summary_stats(self) -> dict:
        """
        Get summary statistics for all evaluations.
        
        Returns:
            Dictionary with summary statistics
        """
        if not self.evaluation_results:
            return {}
        
        total = len(self.evaluation_results)
        sql_exact_matches = sum(1 for r in self.evaluation_results.values()
                               if r.get('res_reason') == 'sql exact match')
        db_result_matches = sum(1 for r in self.evaluation_results.values()
                               if r.get('res_bool', False) and r.get('res_reason') != 'sql exact match')
        total_matches = sum(1 for r in self.evaluation_results.values()
                           if r.get('res_bool', False))
        
        return {
            'total_queries': total,
            'sql_exact_matches': sql_exact_matches,
            'sql_exact_match_rate': sql_exact_matches / total if total > 0 else 0,
            'db_result_matches': db_result_matches,
            'db_result_match_rate': db_result_matches / total if total > 0 else 0,
            'total_matches': total_matches,
            'total_match_rate': total_matches / total if total > 0 else 0,
        }
    
    
    def get_detailed_stats_from_db(self) -> dict:
        """
        Get comprehensive evaluation statistics grouped by model and experiment_name.
        Includes accuracy, result reason breakdowns, soft correct counts, etc.
        
        Returns:
            Dictionary with detailed statistics for each model/experiment combination
        """
        if not self.results_db_path:
            logger.warning("No results database path configured")
            return {}
        
        try:
            conn = sqlite3.connect(self.results_db_path)
            
            # Query all results with res_bool and res_reason
            query = """
            SELECT 
                model,
                experiment_name,
                res_bool,
                res_reason
            FROM results
            WHERE res_bool IS NOT NULL OR res_reason IS NOT NULL
            ORDER BY model, experiment_name
            """
            
            df_all = pd.read_sql_query(query, conn)
            conn.close()
            
            all_results = {}
            res_reasons = set()
            
            logger.info("\n" + "=" * 140)
            logger.info("📊 DETAILED EVALUATION STATISTICS BY MODEL & EXPERIMENT")
            logger.info("=" * 140)
            
            # Group by model and experiment
            for (model, exp_name), df_res in df_all.groupby(['model', 'experiment_name']):
                name = f"{model}_{exp_name}"
                
                # Display reason value counts
                logger.info(f"\n🔍 {name} - Result Reason Distribution:")
                logger.info(df_res['res_reason'].value_counts().to_string())
                
                # Track unique reasons
                res_reasons.update(df_res['res_reason'].unique())
                
                # Calculate accuracy
                accuracy = sum(df_res['res_bool']) / len(df_res) if len(df_res) > 0 else 0
                
                # Count specific categories
                num_unanswerable = (df_res['res_reason'] == 'question unanswerable').sum()
                sql_exact_match = (df_res['res_reason'] == 'sql exact match').sum()
                num_db_error = (df_res['res_reason'] == 'db error').sum()
                
                # Soft correct: ignoring id column or column names
                soft_correct = df_res[
                    (df_res['res_reason'] == 'correct (ignoring id column)') |
                    (df_res['res_reason'] == 'correct (ignoring column names)')
                ].shape[0]
                
                # Result exact match
                res_exact_match = (df_res['res_reason'] == 'result exact match').sum()
                
                # Incorrect results - any 'incorrect result' entry
                incorrect_result = (df_res['res_reason'] == 'incorrect result').sum()
                
                # Other specific reasons
                no_sql = (df_res['res_reason'] == 'no SQL returned').sum()
                unknown = (df_res['res_reason'] == 'unknown').sum()
                
                logger.info(f"\n✅ Accuracy for {name}: {accuracy:.2%}")
                
                all_results[name] = {
                    'total': int(len(df_res)),
                    'accuracy': round(accuracy, 4),
                    'true': int((df_res['res_bool'] == True).sum()),
                    'false': int((df_res['res_bool'] == False).sum()),
                    'result_exact_match': int(res_exact_match),
                    'sql_exact_match': int(sql_exact_match),
                    'soft_correct': int(soft_correct),
                    'question_unanswerable': int(num_unanswerable),
                    'db_error': int(num_db_error),
                    'incorrect_result': int(incorrect_result),
                    'no_sql_returned': int(no_sql),
                    'unknown': int(unknown),
                }
            
            logger.info("\n" + "=" * 140)
            logger.info("📈 SUMMARY STATISTICS")
            logger.info("=" * 140)
            logger.info(f"Unique result reasons found: {sorted(res_reasons)}")
            logger.info("=" * 140 + "\n")
            
            return all_results
        
        except Exception as e:
            logger.error(f"Error querying database for detailed stats: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def save_results(self, output_path: str):
        """
        Save evaluation results to JSON file.
        
        Args:
            output_path: Path to save results JSON file
        """
        with open(output_path, 'w') as f:
            json.dump(self.evaluation_results, f, indent=2, default=str)
        print(f"Results saved to {output_path}")
    
    def export_to_dataframe(self) -> pd.DataFrame:
        """
        Export evaluation results as pandas DataFrame.
        
        Returns:
            DataFrame with evaluation results
        """
        rows = []
        for query_key, result in self.evaluation_results.items():
            row = {
                'query_key': query_key,
                'question_id': result.get('question_id'),
                'question': result.get('question'),
                'model': result.get('model'),
                'experiment_name': result.get('experiment_name'),
                'pred_sql': result.get('pred_sql'),
                'gold_sql': result.get('gold_sql'),
                'res_bool': result.get('res_bool', False),
                'res_reason': result.get('res_reason'),
            }
            rows.append(row)
        
        return pd.DataFrame(rows)


def evaluate_predictions(pred_path: str, gold_path: str = 'data/output/oncomx/dev_with_dbres.jsonl.gz',
                        cache_db_path: str = 'data/output/oncomx/query_cache.db',
                        results_db_path: str = None,
                        verbose: bool = False,
                        skip_questions: list = None, max_result_size_mb: float = None) -> SQLQueryEvaluator:
    """
    Convenience function to quickly evaluate predictions from database.
    
    Uses SQL exact match first - if SQL matches, returns immediately.
    Otherwise, compares execution results from cache.
    
    Args:
        pred_path: Path to predictions database (.db)
        gold_path: Path to gold standard file (JSONL or JSONL.GZ)
        cache_db_path: Path to query cache database
        results_db_path: Path to results database to store evaluation results
        verbose: Whether to print debug information
        skip_questions: List of question indices to skip (e.g., [98])
        max_result_size_mb: Skip questions with db_result larger than this (in MB). If None, no limit.
        
    Returns:
        SQLQueryEvaluator instance with results
    """
    skip_questions = skip_questions or []
    evaluator = SQLQueryEvaluator(cache_db_path, results_db_path=results_db_path, skip_cache=False)
    
    if results_db_path:
        logger.info(f"💾 Storing evaluation results to: {results_db_path}")
    
    # Evaluate from database
    evaluator.evaluate_from_database(pred_path, gold_path, verbose=verbose, 
                                    skip_questions=skip_questions, 
                                    max_result_size_mb=max_result_size_mb)
    
    return evaluator


if __name__ == "__main__":
    # Example usage
    import sys
    import argparse
    
    # how to run 
    # python result_anaylsis/evaluation_per_sql_query.py data/output/oncomx/results.db -v --skip-question 98
    
    parser = argparse.ArgumentParser(
        description="Evaluate SQL query predictions from database using query cache. Tests SQL exact match first, then execution results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluation_per_sql_query.py data/output/results.db
  python evaluation_per_sql_query.py data/output/results.db --max-result-size-mb 200  # Skip large results
  python evaluation_per_sql_query.py data/output/results.db --skip-questions 98 99  # Skip problematic questions
  python evaluation_per_sql_query.py data/output/results.db --reset-evaluation  # Clear all results and start fresh

Logic:
  1. First checks if SQL queries match exactly (returns immediately if true)
  2. If SQL doesn't match, compares execution results from cache
  3. Stores res_bool (true/false) and res_reason (match type) in database
        """
    )
    
    parser.add_argument("pred_path", help="Path to SQLite database (.db) with predictions")
    parser.add_argument("--gold", "-g", 
                       default="data/output/oncomx/dev_with_dbres.jsonl.gz",
                       help="Path to gold standard file (default: data/output/oncomx/dev_with_dbres.jsonl.gz)")
    parser.add_argument("--cache", "-c",
                       default="'data/output/oncomx/query_cache.db'",
                       help="Path to query cache database (default: 'data/output/oncomx/query_cache.db')")
    parser.add_argument("--skip-questions", type=int, nargs="+",
                       help="Question indices to skip (e.g., --skip-questions 98 99)")
    parser.add_argument("--max-result-size-mb", type=float,
                       help="Skip questions with db_result larger than this (in MB)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Print verbose output")
    parser.add_argument("--reset-evaluation", action="store_true",
                       help="Clear all evaluation results and start fresh (does not run evaluation)")
    
    args = parser.parse_args()
    
    pred_path = args.pred_path
    gold_path = args.gold
    cache_db_path = args.cache
    skip_questions = args.skip_questions or []
    max_result_size_mb = args.max_result_size_mb
    verbose = args.verbose
    reset_evaluation = args.reset_evaluation
    
    # Database path is the pred_path (must be a .db file)
    if not (pred_path.endswith('.db') or pred_path.endswith('.sqlite')):
        logger.error("❌ Error: pred_path must be a SQLite database (.db) file")
        sys.exit(1)
    
    results_db_path = pred_path
    
    try:
        # Handle reset flag first
        if reset_evaluation:
            logger.info("=" * 80)
            logger.info("🔄 Resetting Evaluation Results")
            logger.info("=" * 80)
            
            if not results_db_path:
                logger.error("❌ Cannot reset: No database path specified")
                sys.exit(1)
            
            evaluator = SQLQueryEvaluator(cache_db_path, results_db_path=results_db_path, skip_cache=True)
            if evaluator.clear_evaluation_results():
                logger.info("✅ Evaluation results cleared successfully. Ready to run new evaluation.")
                sys.exit(0)
            else:
                logger.error("❌ Failed to clear evaluation results")
                sys.exit(1)
        
        logger.info("=" * 80)
        logger.info("🚀 Starting SQL Query Evaluation")
        logger.info("=" * 80)
        
        evaluator = evaluate_predictions(pred_path, gold_path, cache_db_path, results_db_path, 
                                        verbose=verbose, skip_questions=skip_questions, 
                                        max_result_size_mb=max_result_size_mb)
        
        # Get statistics by experiment from database
        if results_db_path:
            # Get detailed statistics with breakdowns
            detailed_stats = evaluator.get_detailed_stats_from_db()
            if detailed_stats:
                # Save detailed stats to JSON
                json_path = results_db_path.replace('.db', '_detailed_stats.json')
                with open(json_path, 'w') as f:
                    json.dump(detailed_stats, f, indent=2, default=str)
                logger.info(f"📁 Detailed stats saved to: {json_path}")
    
    except ValueError as e:
        logger.error(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    