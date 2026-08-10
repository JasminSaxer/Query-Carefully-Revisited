from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os
import pandas as pd
import numpy as np
from logging import getLogger
logger = getLogger(__name__)

class question_embedding:
    """Embeds questions and finds the nearest few-shot seed questions by cosine similarity."""

    def __init__(self, model_name):
        self.model_name = model_name

    def encode(self, questions):
        """Encode a list of questions with the sentence-transformers model."""
        self.model = SentenceTransformer(self.model_name)
        return self.model.encode(questions, normalize_embeddings=True)

    def get_nearest_neighbors(self, question, answerable, n=1, embedding = None, dataset= 'oncomx'):
        """Return the n seed questions (answerable or unanswerable) nearest to `question`."""
        if embedding is not None:
            question_embedding = [embedding]
        else:
            question_embedding = self.encode([question])
        
        # get the seed questions 
        if answerable:
            df_seed_embeds = get_seed_questions(self.model_name, dataset = dataset)
        if not answerable:
            df_seed_embeds = get_seed_questions_unanswerable(self.model_name, dataset = dataset)
            
        # Calculate cosine similarity
        embeddings = np.vstack(df_seed_embeds[f'question_embedding_{self.model_name}'].to_numpy())
        similarities = cosine_similarity(question_embedding, embeddings)[0]
        
        # Get the indices of the top n most similar questions
        if not answerable:
            # get the top n most similar questions without the first one
            nearest_indices = similarities.argsort()[-n-1:][::-1][1:]
        else:
            nearest_indices = similarities.argsort()[-n:][::-1]
        
        if 'query' in df_seed_embeds.columns:
            questions_list = df_seed_embeds.loc[nearest_indices, ['question', 'query']]
        else:
            questions_list = df_seed_embeds.loc[nearest_indices, ['question']]
        
        return questions_list
    
    
def get_seed_questions(model_name, dataset='oncomx'):
    """Load (or compute and cache) embeddings for the answerable few-shot seed questions."""
    if dataset == 'oncomx':
        path_seed_embeddings = 'data/input/oncomx/seed_embeddings.pkl'
    elif dataset == 'sm3':
        path_seed_embeddings = 'data/input/sm3/SM3_AQ_seed.pkl'
    else:
        print('dataset not supported')

    # if already computed and saved to pickle, load it, otherwise compute it and save to pickle
    col_name = 'question_embedding_' + model_name
    if os.path.exists(path_seed_embeddings):
        df_seed_emebds = pd.read_pickle(path_seed_embeddings)
        if col_name in df_seed_emebds.columns:
            return df_seed_emebds

    if dataset == 'oncomx':
        path_seed = 'data/input/oncomx/seed.json'
        df_seed_emebds = pd.read_json(path_seed)

    elif dataset == 'sm3':
        path_seed = 'data/input/sm3/raw/SM3_answerable_train.json'
        df_seed_emebds = pd.read_json(path_seed)

    # if not loaded, then compute it and save to pickle
    question_embedder = question_embedding(model_name)
    df_seed_emebds[col_name] = list(question_embedder.encode(df_seed_emebds['question'].tolist()))
    # save to pickle
    df_seed_emebds[['question', 'query', col_name]].to_pickle(path_seed_embeddings)

    return df_seed_emebds[['question', 'query', col_name]]

def get_seed_questions_unanswerable(model_name, dataset='oncomx'):
    """Load (or compute and cache) embeddings for the unanswerable few-shot seed questions."""
    if dataset == 'oncomx':
        path_seed_embeddings = 'data/input/oncomx/unanswerables_embeddings.pkl'
        path_seed = 'data/input/oncomx/unanswerable_questions.csv'

    elif dataset == 'sm3':
        path_seed_embeddings = 'data/input/sm3/SM3_NAQ_seed.pkl'
        logger.info(f'Loading seed questions from: {path_seed_embeddings}')
        path_seed = 'data/input/sm3/SM3_unanswerable_train.csv'

    # Load the seed questions from a file
    col_name = 'question_embedding_' + model_name
    if os.path.exists(path_seed_embeddings):
        df_seed_emebds = pd.read_pickle(path_seed_embeddings)
        if col_name in df_seed_emebds.columns:
            return df_seed_emebds

    question_embedder = question_embedding(model_name)
    df_seed_emebds = pd.read_csv(path_seed, sep = '\t')
    df_seed_emebds[col_name] = list(question_embedder.encode(df_seed_emebds['question'].tolist()))
    # save to pickle
    df_seed_emebds[['question',col_name]].to_pickle(path_seed_embeddings)
    
    return df_seed_emebds[['question', col_name]]

if __name__ == "__main__":
    # example usage: find the 5 nearest unanswerable seed questions for a new question
    question_embedder = question_embedding('Alibaba-NLP/gte-Qwen2-1.5B-instruct')
    questions = question_embedder.get_nearest_neighbors('Which patient had the allergy Allergy to substance (finding)?', n=5, answerable=False, dataset='sm3')
    print(questions)