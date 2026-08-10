import time

from src.agents.llm_agent import OllamaAgent, SwissAIResearchPlatformAgent
from src.agents.postgres_agent import PostgresAgent
from src.prompts.user_prompts import get_correct_sql_prompt
from src.query_cache import QueryCache
import logging



# Get logger (configured by main)
logger = logging.getLogger(__name__)

# Query cache (will be initialized via initialize_query_cache())
query_cache = None

def initialize_query_cache(cache_db_path: str = 'data/output/oncomx/query_cache.db'):
    """Initialize the query cache with a specific database path.
    
    Args:
        cache_db_path: Path to the query cache database
    """
    global query_cache
    query_cache = QueryCache(cache_db_path)
    logger.info(f'Query cache initialized with path: {cache_db_path}')



def NL2SQL(prompt, system_prompt='', model='', database='oncomx', check_for_error=False, check_return_sql=False, get_db_result=True, no_think=False, formated_response=False):
    """Run a question through an LLM to get SQL, optionally executing it and retrying on error.

    Returns (sql_query, chat_history, db_result, duration_seconds).
    """
    logger.info('Running prompt...')
    start_time = time.time()

    if '/' in model and model !='MichelRosselli/apertus:70b-instruct-2509-q4_k_m':
        logger.debug(f'Using SwissAIResearchPlatformAgent for model: {model}')
        llm_agent = SwissAIResearchPlatformAgent(model=model, system_prompt=system_prompt, 
                                                 no_think=no_think, 
                                                 formated_response=formated_response)
    else:
        llm_agent = OllamaAgent(model=model, system_prompt=system_prompt, no_think=no_think, formated_response=formated_response)

    # get llm response
    sql_query = llm_agent.get_llm_response(prompt)
    
    if sql_query is None:
        logger.info('LLM returned no response')
        return None, llm_agent.history[1:], None, time.time() - start_time
    
    # if unanserable question, return it..
    if 'unanswerable question' in sql_query.lower():
        logger.info('Unanswerable question detected')
        return 'unanswerable question', llm_agent.history[1:], None, time.time() - start_time
    
    # if no sql query extracted and no unanswerable question in LLM response, ask the LLM to return a SQL query or 'unanswerable question'
    if sql_query == '':
        logger.info('No SQL query found in the response')

        # tell llm to return an sql query or 'cannot be answered'
        if check_return_sql:
            logger.info('Asking LLM to return a SQL query or "unanswerable question"')
            sql_query = llm_agent.get_llm_response(
                "Please return a SQL query or 'unanswerable question' if the question cannot be answered with an SQL Query on the database.")
            logger.info(f'LLM Response:\n{sql_query}')
            
            # check again if the response is a SQL query or 'unanswerable question'
            if 'unanswerable question' in sql_query.lower():
                return 'unanswerable question', llm_agent.history[1:], None, time.time() - start_time
            else:
                if sql_query == '':
                    logger.debug('No SQL query found in the response')
                    return None, llm_agent.history[1:], None, time.time() - start_time
    
    # run sql query and check for error and correct
    if check_for_error and get_db_result:
        logger.info('Checking for SQL query execution error')
        n_retires = 0
        max_retries = 3
        
        db_res = 'error: not yet run'
        while 'error' in db_res and n_retires < max_retries:
            logger.info('Running SQL query...')
            
            if sql_query is None:
                logger.debug('No SQL query found in the response')
                return None, llm_agent.history[1:], None, time.time() - start_time
            
            db_res = SQL2res(sql_query, database=database)
            if db_res is None: 
                db_res = 'error: db_res is None'
            
            if 'error' in db_res:
                logger.info('Error in SQL query execution, trying to correct sql...')
                logger.debug(f'Error message: {db_res}')
                sql_query = correct_sql_query(db_res, llm_agent, sql_query)
                
                if sql_query is None:
                    logger.debug('No SQL query found in the response after correction attempt')
                    sql_query = 'error: no SQL query found after correction attempt'
                    return None, llm_agent.history[1:], None, time.time() - start_time
                    
                    
                elif 'unanswerable question' in sql_query.lower():
                    logger.debug('LLM indicates the question is unanswerable after SQL correction attempts')
                    return 'unanswerable question', llm_agent.history[1:], None, time.time() - start_time
                
                n_retires += 1
                logger.debug(f'SQL_query corrected try {n_retires}: \n{sql_query}')
    
    
    # just get the result without correcting error
    else:
        if sql_query is not None:
            if get_db_result:
                # run the SQL query
                logger.info('Running SQL query...')
                db_res = SQL2res(sql_query, database=database)
            else:
                # check if found an sql query or unanswerable quetion if not check again to return either $
                if not ('unanswerable' in sql_query.lower() or 'select' in sql_query.lower()):
                    sql_query = llm_agent.get_llm_response(
                        "Please return a SQL query or 'unanswerable question' if the question cannot be answered with an SQL Query on the database.")
                    logger.info(f'LLM Response:\n{sql_query}')
                    
                db_res = 'Not getting DB result as per option setting'
        else:
            db_res = None
            logger.debug('No SQL query found in the response')
            
    logger.debug(f'Total time taken for NL2SQL: {time.time() - start_time:.2f} seconds')
    return sql_query, llm_agent.history[1:], db_res, time.time() - start_time

def correct_sql_query(db_result, llm_agent, failed_sql_query):
    """Ask the LLM to fix a SQL query given the database error it produced."""
    logger.debug('Error in SQL query execution')
    
    correct_sql_prompt = get_correct_sql_prompt(db_result, failed_sql_query)
    sql_query = llm_agent.get_llm_response(correct_sql_prompt)
    logger.debug('LLM Prompt for SQL correction:\n' + correct_sql_prompt)
    logger.debug(f'LLM response for SQL correction:\n{sql_query}')
    return sql_query

def SQL2res(SQL_query, database='oncomx'):
    """Execute a SQL query against `database`, using (and populating) the query cache."""
    logger.debug(f'Running SQL query: {SQL_query}')
    
    # Check cache first
    cached_result = query_cache.get(SQL_query)
    if cached_result is not None:
        logger.info(f'Result retrieved from cache')
        return cached_result
    
    # If not in cache, run the query
    agent = PostgresAgent(database=database)
    db_result = agent.run_query(SQL_query)
    agent.close()
    
    # Cache the result
    query_cache.set(SQL_query, db_result)

    if db_result is None: 
        logger.error('DB result is None')

    return db_result
