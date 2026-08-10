"""
Evaluation module for unanswerable questions assessment.
This module evaluates predictions for unanswerable questions using a simple binary check:
True if the prediction is 'unanswerable question', False otherwise.
"""

import json
import pandas as pd
import sqlite3
import logging
from pathlib import Path
from tqdm import tqdm
import sys
import warnings

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

warnings.filterwarnings("ignore", category=FutureWarning)


class UnanswereableQuestionEvaluator:
    """Simple evaluator for unanswerable questions."""
    
    def __init__(self, results_db_path: str = None):
        """
        Initialize the unanswerable question evaluator.
        
        Args:
            results_db_path: Path to the results database (to store evaluation results)
        """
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
    def evaluate_unanswerable(sql_answer: str) -> tuple:
        """
        Simple evaluation: check if sql_answer is 'unanswerable question'.
        
        Args:
            sql_answer: The SQL answer string or any answer representation
            
        Returns:
            Tuple of (res_bool: bool, res_reason: str)
        """
        
        # print('Evaluating unanswerable question prediction...')
        if sql_answer is None:
            return False, 'no_answer'
        
        sql_answer_str = str(sql_answer).strip().lower()
        
        if sql_answer_str == 'unanswerable question':
            return True, 'correctly_marked_unanswerable'
        else:
            return False, 'not_unanswerable'
    
    def evaluate_from_database(self, results_db_path: str, 
                              verbose: bool = False, skip_questions: list = None) -> dict:
        """
        Evaluate unanswerable question predictions stored in a SQLite results database.
        
        Args:
            results_db_path: Path to SQLite results database (results.db)
            verbose: Whether to print debug information
            skip_questions: List of question indices to skip (e.g., [98])
            
        Returns:
            Dictionary mapping prediction IDs to evaluation results
        """
        skip_questions = skip_questions or []
        results = {}
        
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
            
            # Fetch all predictions sorted by id
            results_cursor.execute('''
                SELECT id, question_id, question, model, experiment_name, sql_query, res_bool, res_reason
                FROM results
                ORDER BY id
            ''')
            
            predictions = results_cursor.fetchall()
            results_conn.close()
            
            matched_questions = 0
            skipped_already_evaluated = 0
            
            pbar = tqdm(total=len(predictions), desc="⏳ Evaluating unanswerable questions", unit=" predictions")
            
            for pred_row in predictions:
                try:
                    # print(pred_row['id'])
                    db_id = pred_row['id']
                    question_id = pred_row['question_id']
                    question = pred_row['question']
                    sql_answer = pred_row['sql_query']
                    
                    pbar.update(1)
                   
                    # Skip specified questions
                    if question_id in skip_questions:
                        if verbose:
                            pbar.write(f"⏭️  Skipping question {question_id} (in skip list)")
                        continue
                    
                    # Check if result already exists
                    if pred_row['res_bool'] is not None or pred_row['res_reason'] is not None:
                        skipped_already_evaluated += 1
                        if verbose:
                            pbar.write(f"⏭️  Skipping row {db_id}: Already evaluated")
                        continue
                    
                    matched_questions += 1
                    
                    # Evaluate using simple binary check
                    res_bool, res_reason = self.evaluate_unanswerable(sql_answer)
                    
                    # Store result with unique key
                    result_key = f"{db_id}_{question[:30]}"
                    results[result_key] = {
                        'id': db_id,
                        'question_id': question_id,
                        'question': question,
                        'model': pred_row['model'],
                        'experiment_name': pred_row['experiment_name'],
                        'sql_query': sql_answer,
                        'res_bool': res_bool,
                        'res_reason': res_reason
                    }
                    
                    # Store result directly to database
                    self._store_result_to_db(db_id, res_bool, res_reason)
                
                except Exception as e:
                    if verbose:
                        pbar.write(f"❌ Error processing prediction {pred_row['id']}: {e}")
                    continue
            
            pbar.close()
        
        except Exception as e:
            logger.error(f"❌ Error during evaluation: {e}")
            raise
        
        # Log summary statistics
        logger.info(f"\n✅ Evaluation Complete!")
        logger.info(f"  📊 Total predictions: {total_rows}")
        logger.info(f"  ✓ Evaluated results: {matched_questions}")
        logger.info(f"  ⏭️  Already evaluated: {skipped_already_evaluated}")
        logger.info(f"  📈 Stored results: {len(results)}")
        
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
        correct_unanswerable = sum(1 for r in self.evaluation_results.values()
                                   if r.get('res_bool', False))
        
        return {
            'total_predictions': total,
            'correctly_marked_unanswerable': correct_unanswerable,
            'accuracy': correct_unanswerable / total if total > 0 else 0,
            'incorrectly_marked': total - correct_unanswerable,
            'error_rate': (total - correct_unanswerable) / total if total > 0 else 0,
        }
    
    def get_detailed_stats_from_db(self) -> dict:
        """
        Get comprehensive evaluation statistics grouped by model and experiment_name.
        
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
            
            logger.info("\n" + "=" * 100)
            logger.info("📊 DETAILED EVALUATION STATISTICS BY MODEL & EXPERIMENT")
            logger.info("=" * 100)
            
            # Group by model and experiment
            for (model, exp_name), df_res in df_all.groupby(['model', 'experiment_name']):
                name = f"{model}_{exp_name}"
                
                # Display reason value counts
                logger.info(f"\n🔍 {name} - Result Reason Distribution:")
                logger.info(df_res['res_reason'].value_counts().to_string())
                
                # Calculate accuracy
                accuracy = sum(df_res['res_bool']) / len(df_res) if len(df_res) > 0 else 0
                
                # Count categories
                correctly_marked = (df_res['res_bool'] == True).sum()
                incorrectly_marked = (df_res['res_bool'] == False).sum()
                
                logger.info(f"\n✅ Accuracy for {name}: {accuracy:.2%}")
                
                all_results[name] = {
                    'total': int(len(df_res)),
                    'accuracy': round(accuracy, 4),
                    'correctly_marked_unanswerable': int(correctly_marked),
                    'incorrectly_marked': int(incorrectly_marked),
                }
            
            logger.info("\n" + "=" * 100)
            return all_results
        
        except Exception as e:
            logger.error(f"Error retrieving statistics from database: {e}")
            return {}
    
    def results_to_dataframe(self) -> pd.DataFrame:
        """
        Convert evaluation results to a pandas DataFrame for analysis.
        
        Returns:
            DataFrame with evaluation results
        """
        if not self.evaluation_results:
            return pd.DataFrame()
        
        rows = []
        for result_key, result in self.evaluation_results.items():
            row = {
                'db_id': result.get('db_id'),
                'question_id': result.get('question_id'),
                'question': result.get('question'),
                'model': result.get('model'),
                'experiment_name': result.get('experiment_name'),
                'sql_answer': result.get('sql_answer'),
                'res_bool': result.get('res_bool', False),
                'res_reason': result.get('res_reason'),
            }
            rows.append(row)
        
        return pd.DataFrame(rows)


def evaluate_unanswerable(pred_path: str, results_db_path: str = None,
                         verbose: bool = False,
                         skip_questions: list = None) -> UnanswereableQuestionEvaluator:
    """
    Convenience function to quickly evaluate unanswerable question predictions from database.
    
    Simple binary check: True if sql_answer == 'unanswerable question', False otherwise.
    
    Args:
        pred_path: Path to predictions database (.db)
        results_db_path: Path to results database to store evaluation results (same as pred_path if not specified)
        verbose: Whether to print debug information
        skip_questions: List of question indices to skip (e.g., [98])
        
    Returns:
        UnanswereableQuestionEvaluator instance with results
    """
    skip_questions = skip_questions or []
    results_db_path = results_db_path or pred_path
    
    evaluator = UnanswereableQuestionEvaluator(results_db_path=results_db_path)
    
    logger.info(f"💾 Storing evaluation results to: {results_db_path}")
    
    # Evaluate from database
    evaluator.evaluate_from_database(pred_path, verbose=verbose, skip_questions=skip_questions)
    
    return evaluator


if __name__ == "__main__":
    import argparse
    
    # how to run 
    # python result_anaylsis/evaluation_unanswerable_questions.py data/output/oncomx/results.db -v --skip-question 98
    
    parser = argparse.ArgumentParser(
        description="Evaluate unanswerable question predictions from database. Simple binary check: True if answer is 'unanswerable question', False otherwise.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluation_unanswerable_questions.py data/output/results.db
  python evaluation_unanswerable_questions.py data/output/results.db --skip-questions 98 99
  python evaluation_unanswerable_questions.py data/output/results.db --reset-evaluation

Logic:
  Simple binary check: 
  - Returns True if sql_answer == 'unanswerable question'
  - Returns False otherwise
  - Stores res_bool (true/false) and res_reason (correctly/incorrectly marked) in database
        """
    )
    
    parser.add_argument("pred_path", help="Path to SQLite database (.db) with predictions")
    parser.add_argument("--skip-questions", type=int, nargs="+",
                       help="Question indices to skip (e.g., --skip-questions 98 99)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Print verbose output")
    parser.add_argument("--reset-evaluation", action="store_true",
                       help="Clear all evaluation results and start fresh (does not run evaluation)")
    
    args = parser.parse_args()
    
    pred_path = args.pred_path
    skip_questions = args.skip_questions or []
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
            
            evaluator = UnanswereableQuestionEvaluator(results_db_path=results_db_path)
            if evaluator.clear_evaluation_results():
                logger.info("✅ Evaluation results cleared successfully. Ready to run new evaluation.")
                sys.exit(0)
            else:
                logger.error("❌ Failed to clear evaluation results")
                sys.exit(1)
        
        logger.info("=" * 80)
        logger.info("🚀 Starting Unanswerable Question Evaluation")
        logger.info("=" * 80)
        
        evaluator = evaluate_unanswerable(pred_path, results_db_path, 
                                         verbose=verbose, skip_questions=skip_questions)
        
        # Get summary stats
        summary_stats = evaluator.get_summary_stats()
        if summary_stats:
            logger.info(f"\n📈 Summary Statistics:")
            for key, value in summary_stats.items():
                if isinstance(value, float):
                    logger.info(f"  {key}: {value:.2%}" if key.endswith('_rate') or key == 'accuracy' else f"  {key}: {value:.4f}")
                else:
                    logger.info(f"  {key}: {value}")
        
        # Get detailed statistics by experiment from database
        if results_db_path:
            detailed_stats = evaluator.get_detailed_stats_from_db()
            # Save detailed stats to JSON
            json_path = results_db_path.replace('.db', '_unanswerable_stats.json')
            with open(json_path, 'w') as f:
                json.dump(detailed_stats, f, indent=2, default=str)
            logger.info(f"📁 Detailed stats saved to: {json_path}")
    
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
