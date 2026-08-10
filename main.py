from src.pipeline import NL2SQL, initialize_query_cache
from src.prompts.user_prompts import get_prompt
from src.agents.llm_agent import is_model_available
from src.result_db import ResultDatabase
import pandas as pd
from tqdm import tqdm 
from time import time
import os
import simplejson as json
import logging
from datetime import datetime
import dotenv

dotenv.load_dotenv()

tqdm.pandas()

def get_llm_response(question, model, option, question_embedding, dataset='oncomx', all_in_systemprompt=False, check_for_error=False, get_db_result=True, no_think=False):

    system_prompt, user_prompt = get_prompt(option, 
                    question, 
                    question_embedding=question_embedding, 
                    all_in_systemprompt=all_in_systemprompt, 
                    dataset=dataset
                    )
    
    # Get the result from the pipeline
    sql_query, LM_response, db_res, duration = NL2SQL(user_prompt, system_prompt=system_prompt, model=model, 
                                            database = dataset,
                                            check_for_error=check_for_error, 
                                            check_return_sql=option.get('check_return_sql', True), 
                                            get_db_result=get_db_result,
                                            no_think=no_think, 
                                            formated_response=option.get('formated_response', False))
    
    return sql_query, LM_response, db_res, duration

def run_options(dataset='oncomx', unanswerable_qs=False, model="apertus-ai/Apertus-v1.5-70B", no_think=False, formated_response = True):
    logger = logging.getLogger(__name__)
    logger.info("Starting run_options execution")
    
    if dataset=='oncomx':
        cache_db = 'data/output/oncomx/query_cache.db'
        if unanswerable_qs:
            df = pd.read_pickle('data/input/oncomx/unanswerables_embeddings.pkl')
            output_db = 'data/output/oncomx/unanswerables_results.db'
        else: 
            df = pd.read_pickle('data/input/oncomx/dev_with_embeddings.pkl')
            output_db = 'data/output/oncomx/results.db'

    elif dataset == 'sm3':
        cache_db = 'data/output/sm3/query_cache.db'
        if unanswerable_qs:
            df = pd.read_pickle('data/input/sm3/SM3_NAQ_with_embeddings.pkl')
            output_db = 'data/output/sm3/unanswerables_results.db'
        else:        
            df = pd.read_pickle('data/input/sm3/SM3_AQ_sample_10perclass_with_embeddings.pkl')
            output_db = 'data/output/sm3/results.db'

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # Initialize query cache with dataset-specific path
    initialize_query_cache(cache_db)
    
    logger.info(f'Dataset: {dataset}, Unanswerable Questions set: {unanswerable_qs}')
    logger.info(f"Loaded dataframe with {len(df)} rows")
    
        
    if ':' in model:
        experiment_appendix='_ollama'
    else:
        experiment_appendix = '_swissapi'

    if no_think:
        experiment_appendix += '_nothink'
    if formated_response:
        experiment_appendix += '_formatedResponse'


    print('Model: ', model)
    logger.info(f"Processing model: {model}")
    is_model_available(model)
    
    n_times_to_run = 3

    # running all options
    options = []
    
    options_to_run = [
                    # (0, 0, False), 
                    # (0, 0, True), 
                    # (1, 0, True), 
                    # (3, 0, True), 
                    # (5, 0, True), 
                    # (0, 1, True), 
                    # (0, 3, True), 
                    # (0, 5, True),
                    # (1, 1, True), 
                    # (3, 3, True), 
                    (5, 5, True) 
                    ] 

    for run in range(n_times_to_run):
        for quna_n, seed_n, dna_bool in options_to_run:            
            option_template = {
                    'experiment_name': f'fs_quna{quna_n}_seed{seed_n}_dna{dna_bool}{experiment_appendix}_{run}',
                    'do_not_answer': dna_bool,
                    'few_shot_seed': seed_n,
                    'few_shot_quna': quna_n,
                    'all_in_systemprompt': True, 
                    'check_for_error': True, 
                    'no_think': no_think, 
                    'formated_response': formated_response
                }
            options.append(option_template)
    
    model_str = model.replace('/', '_')
    
    folder = f'data/output/{dataset}/{model_str}/dev/'
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    # Initialize single database for all experiments with this model
    db = ResultDatabase(output_db)
    
    
    # only if not in swissai research platform
    if 'ollama' in experiment_appendix:
        # loading model into memory before processing to save time (especially for large models)
        logger.info(f"Loading model {model} into memory before processing...")
        get_llm_response("Hi", model, {
                                'experiment_name': 'load_method',
                                'do_not_answer': False,
                                'few_shot_seed': 0,
                                'few_shot_quna': 0,
                                'all_in_systemprompt': True, 
                                'check_for_error': False, 
                                'formated_response':formated_response
                            }, 
                            question_embedding=None, 
                            dataset=dataset, 
                            all_in_systemprompt=True,
                            check_for_error=False, get_db_result=False, 
                            no_think=no_think)

    question_embedder_model = 'Alibaba-NLP/gte-Qwen2-1.5B-instruct'
    col_question_embedding = f'question_embedding_{question_embedder_model}'
    for option in options:
        logger.info(f"Running with options: {option}")

        if  col_question_embedding in df.columns:
            question_embedding = df.iloc[0][col_question_embedding]
        else:
            logger.debug(f'{col_question_embedding} not in df.columns {df.columns}')
            question_embedding = None
        # save the prompt 
        system_prompt, user_prompt = get_prompt(option, 
                            df.iloc[0]['question'], 
                            question_embedding=question_embedding,
                            all_in_systemprompt=option['all_in_systemprompt'], 
                            dataset=dataset
                            )
        
        # save prompts to file
        with open(os.path.join(folder, f"system_prompt_{option['experiment_name']}.txt"), "w") as f:
            f.write(system_prompt)
        with open(os.path.join(folder, f"user_prompt_{option['experiment_name']}.txt"), "w") as f:
            f.write(user_prompt)
        
        # Get summary of current progress
        summary = db.get_results_summary(option['experiment_name'], model)
        logger.info(f"Current progress - Total: {summary['total']}, Successful: {summary['successful']}, Failed: {summary['failed']}")
        
        # run the options
        logger.info(f"Starting processing for {option['experiment_name']}")
        start_t = time()            
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"{option['experiment_name']}"):
            # Check if this question already has a complete result in the database
            # (both sql_query and db_result must be non-NULL)
            question_id = str(idx)
            if db.has_complete_result(question_id, model, option['experiment_name'], sql_query_not_null=True):
                # logger.debug(f"Question {idx} already has complete result, skipping...")
                continue
            
            logger.info(f"Processing question {idx}: {row['question']}")
            
            if col_question_embedding in row:
                question_embedding = row[col_question_embedding]
            else:
                question_embedding = None
                
            sql_res, LLM_response, db_result, total_time = get_llm_response(
                row['question'], 
                model, 
                option, 
                dataset=dataset,
                question_embedding=question_embedding, 
                all_in_systemprompt=option['all_in_systemprompt'], 
                check_for_error=option.get('check_for_error', False), 
                get_db_result=True,  # Only get db_result if not unanswerable questions, to save time
                no_think=option.get('no_think', False)
            )
            # Extract error if present
            db_error = None
            if isinstance(db_result, dict) and 'error' in db_result:
                db_error = db_result.get('error', 'Unknown error')
            
            # Save result to database (db_result is cached separately)
            try:
                # Convert LLM response to JSON if it's a list/dict
                lm_response_json = json.dumps(LLM_response) if isinstance(LLM_response, (list, dict)) else LLM_response
                
                db.save_result(
                    question_id=question_id,
                    question=row['question'],
                    model=model,
                    experiment_name=option['experiment_name'],
                    sql_query=sql_res,
                    lm_response=lm_response_json,
                    db_error=db_error, 
                    total_time=total_time
                )
                logger.debug(f"Saved result for question {idx}")
            except Exception as e:
                logger.error(f"Failed to save result for question {idx}: {e}")
        
        end_t = time()
        elapsed_time = end_t - start_t
        logger.info(f'Time taken: {elapsed_time:.2f} seconds for {option["experiment_name"]}')
        
        # Print final summary
        final_summary = db.get_results_summary(option['experiment_name'], model)
        logger.info(f"Final results - Total: {final_summary['total']}, Successful: {final_summary['successful']}, Failed: {final_summary['failed']}")

def setup_logging():
    """Set up centralized logging for the entire application."""
    log_dir = 'logs'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_filename = os.path.join(log_dir, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Capture all levels of logs
    
    # Remove any existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # File handler - DEBUG level for detailed logging
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.DEBUG)
    
    # Console handler - INFO level for user-facing messages
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to root logger
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return logging.getLogger(__name__)

def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 't', '1', 'yes', 'y'):
        return True
    if value.lower() in ('false', 'f', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {value}")

if __name__ == "__main__":
    from pprint import pprint
    import argparse

    parser = argparse.ArgumentParser(description="Run NL2SQL experiments.")
    parser.add_argument('model', nargs='?', default='',
                         help="Model name to run, e.g. 'zai-org/GLM-4.7-Flash'.")
    parser.add_argument('dataset', nargs='?', default=None, choices=['oncomx', 'sm3'],
                         help="Dataset to run (oncomx or sm3). If omitted, runs all dataset/unanswerable combinations.")
    parser.add_argument('unanswerable_qs', nargs='?', default=None, type=str2bool,
                         help="Whether to use the unanswerable questions set (True/False).")
    parser.add_argument('nothink', nargs='?', default=False, type=str2bool,
                             help="Whether to use nothink.")

    args = parser.parse_args()

    # Set up logging first
    logger = setup_logging()
    logger.info("Application started")

    model = args.model if args.model else ''

    if args.dataset is not None and args.unanswerable_qs is not None:
        run_options(dataset=args.dataset, unanswerable_qs=args.unanswerable_qs, model=model, no_think=args.nothink)
    else:
        # # # running all datasets:
        run_options(dataset='oncomx', unanswerable_qs=False, model=model, no_think=args.nothink)
        run_options(dataset='oncomx', unanswerable_qs=True, model=model, no_think=args.nothink)

        run_options(dataset='sm3', unanswerable_qs=False, model=model, no_think=args.nothink)
        run_options(dataset='sm3', unanswerable_qs=True, model=model, no_think=args.nothink)