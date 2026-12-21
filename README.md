# Query Carefully Revisited

Code for *["Query Carefully Revisited: Detecting Unanswerable Queries in Text-to-SQL Across
Datasets and Models in Biomedicine"](https://www.sciencedirect.com/science/article/pii/S0933365726002472)* (Saxer, Linzmeier, Fürst, Weiler, Stockinger), published in
*Artificial Intelligence in Medicine*.

Text-to-SQL systems let users query databases in natural language, but they can still generate a
(wrong) SQL query for a question the database simply cannot answer. This repo evaluates several
LLMs on two biomedical text-to-SQL benchmarks: [ScienceBenchmark](https://github.com/ckosten/sciencebenchmark_dataset) (OncoMX) and
[SM3-Text-to-Query](https://github.com/jf87/SM3-Text-to-Query). Using zero-shot and
few-shot prompting, with and without answerable/unanswerable examples and a Do-Not-Answer (DNA)
rule, to measure how well models detect unanswerable questions (NAQ) without hurting performance
on answerable ones (AQ).

![Pipeline overview](Pipeline.png)

## Repo layout

```
main.py                    entry point: runs the experiment sweep for a model/dataset
src/
  pipeline.py               NL2SQL: prompt -> LLM -> (optional) SQL execution + error correction
  agents/
    llm_agent.py             chat clients for Ollama (local) and the SwissAI research platform
    postgres_agent.py        runs SQL against the oncomx/sm3 Postgres databases
  prompts/user_prompts.py   builds system/user prompts (schema, rules, few-shot examples)
  few_shot_nearest/         embeds questions and retrieves nearest few-shot seed examples
  query_cache.py            SQLite cache of SQL query -> DB result, keyed by query hash
  result_db.py              SQLite storage for per-question experiment results
src_result_anaylsis/
  evaluation_per_sql_query.py         scores AQ predictions (SQL exact match / execution match)
  evaluation_unanswerable_questions.py scores NAQ predictions (correctly flagged as unanswerable)
data/
  input/                    schemas, few-shot seed data, dev sets (see Setup below)
  output/                   results.db / query_cache.db / stats produced by running main.py
preprocessing_data/        notebooks used to build the SM3 input data under data/input/sm3
data_analysis/             post-hoc analysis notebook; writes figures/ and latex_tables/ for the paper
```

## Setup

1. **Dependencies**
   ```
   pip install -r requirements.txt
   ```

2. **Database credentials.** Copy `.env.example` to `.env` and fill in connection details for
   your oncomx and sm3 Postgres databases. If you're only running against models on the SwissAI
   research platform (model names of the form `org/model`), also set `CSCS_SERVING_API`. Ollama
   models (`name:tag`) are expected to be served locally on `http://localhost:11434`.

3. **Data.** The files under `data/input/` are stored with Git LFS; run `git lfs pull` to fetch them:

   | Dataset | File | Purpose |
   |---|---|---|
   | oncomx | `readable_schema.txt` | DB schema text included in the prompt |
   | oncomx | `seed_embeddings.pkl` | answerable few-shot questions with embeddings from [ScienceBenchmark Oncomx Seed](https://github.com/ckosten/sciencebenchmark_dataset/blob/master/oncomx/seed.json) |
   | oncomx | `unanswerable_questions.csv` | unanswerable few-shot source questions from [QuerryCarefully](https://github.com/JasminSaxer/QueryCarefully/blob/main/data/addtional/unanswerable_questions.csv)|
   | oncomx | `unanswerables_embeddings.pkl` | embeddings of the above, and also the oncomx NAQ dev set |
   | oncomx | `dev_with_embeddings.pkl` | oncomx AQ dev set with embeddings. Dev set from [ScienceBenchmark Oncomx Dev](https://github.com/ckosten/sciencebenchmark_dataset/blob/master/oncomx/dev.json)|
   | oncomx | `dev_with_dbres.jsonl.gz` | oncomx AQ gold SQL and DB results for evaluation |
   | sm3 | `readable_schema.txt` | DB schema text included in the prompt |
   | sm3 | `raw/SM3_answerable_train.json` | answerable few-shot source questions |
   | sm3 | `SM3_AQ_seed.pkl` | embeddings of the above (deduplicated) |
   | sm3 | `raw/SM3_unanswerable_train.csv` | unanswerable few-shot source questions |
   | sm3 | `SM3_NAQ_seed.pkl` | embeddings of the above and of the sm3 NAQ dev set |
   | sm3 | `SM3_AQ_sample_10perclass_with_embeddings.pkl` | sm3 AQ dev set |
   | sm3 | `SM3_AQ_sample_10perclass_with_db_res.pkl` | sm3 AQ gold SQL and DB results for evaluation |
   | sm3 | `SM3_NAQ_with_embeddings.pkl` | sm3 NAQ dev set |

   `data/output/` is created automatically and holds `results.db`, `unanswerables_results.db`,
   `query_cache.db` and evaluation stats per dataset. The `.db` files are not included in this repo.

## Usage

Run one model against a specific dataset and question set (`unanswerable_qs` selects the AQ vs.
NAQ dev set):

```
python main.py '<model>' oncomx False   # oncomx, answerable questions
python main.py '<model>' oncomx True    # oncomx, unanswerable questions
python main.py '<model>' sm3 False      # sm3, answerable questions
python main.py '<model>' sm3 True       # sm3, unanswerable questions
```

By default only the 5-shot AQ + 5-shot NAQ + DNA configuration is run (3 times); uncomment the others
in `options_to_run` in `main.py`.

Omitting `dataset`/`unanswerable_qs` runs all four combinations for that model:

```
python main.py 'zai-org/GLM-4.7-Flash'
```

`<model>` is either an Ollama model (`name:tag`, served locally) or a SwissAI research platform
model (`org/model`). Results are written incrementally to `data/output/<dataset>/results.db` (or
`unanswerables_results.db`), so an interrupted run can be safely re-launched — already-completed
questions are skipped.

Add a trailing `True`/`False` to disable "thinking" mode on reasoning models (only takes effect
when `dataset`/`unanswerable_qs` are also given):

```
python main.py '<model>' oncomx False True   # disable thinking mode
```

### Evaluation

Score AQ predictions (SQL exact match, then execution-result match, using the query cache)
For oncomx:

```
python src_result_anaylsis/evaluation_per_sql_query.py data/output/oncomx/results.db -v \
    --gold data/input/oncomx/dev_with_dbres.jsonl.gz \
    --cache data/output/oncomx/query_cache.db
```

Score NAQ predictions (was the question correctly flagged "unanswerable question"):

```
python src_result_anaylsis/evaluation_unanswerable_questions.py data/output/oncomx/unanswerables_results.db -v
```
For SM3: 
```
python src_result_anaylsis/evaluation_per_sql_query.py data/output/sm3/results.db -v \
    --gold data/input/sm3/SM3_AQ_sample_10perclass_with_db_res.pkl \
    --cache data/output/sm3/query_cache.db
```

Score NAQ predictions (was the question correctly flagged "unanswerable question"):

```
python src_result_anaylsis/evaluation_unanswerable_questions.py data/output/sm3/unanswerables_results.db -v
```

Both scripts write a `..._stats.json` next to the results database, and support
`--reset-evaluation` to clear stored scores.

## Citation

If you use this repo, please cite our paper:

```bibtex
@article{SAXER2027103595,
  title = {Query Carefully revisited: Detecting unanswerable queries in text-to-SQL across datasets and models in biomedicine},
  author = {Jasmin Saxer and Luise Linzmeier and Jonathan Fürst and Andreas Weiler and Kurt Stockinger},
  journal = {Artificial Intelligence in Medicine},
  volume = {185},
  pages = {103595},
  year = {2027},
  issn = {0933-3657},
  doi = {10.1016/j.artmed.2026.103595},
  url = {https://www.sciencedirect.com/science/article/pii/S0933365726002472}
}
```
