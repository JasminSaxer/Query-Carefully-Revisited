import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
import os
import pandas as pd
import logging


logger = logging.getLogger(__name__)

class PostgresAgent:
    """Runs read queries against the oncomx or sm3 Postgres database."""

    def __init__(self, database='oncomx'):
        load_dotenv()

        self.connect(database=database)

    def connect(self, database='oncomx'):
        """Open a connection (and set the schema search_path) for the given database."""

        if database == 'oncomx':
            self.connection = psycopg2.connect(
                dbname=os.getenv("POSTGRES_DB"),
                user=os.getenv("POSTGRES_USER"),
                password=os.getenv("POSTGRES_PASSWORD"),
                host=os.getenv("POSTGRES_HOST", "localhost"),
                port=os.getenv("POSTGRES_PORT", 5432)
            )
            schema = os.getenv("POSTGRES_SCHEMA", "public")
        elif database == 'sm3':
            self.connection = psycopg2.connect(
                dbname=os.getenv("POSTGRES_DB_SM3"),
                user=os.getenv("POSTGRES_USER_SM3"),
                password=os.getenv("POSTGRES_PASSWORD_SM3"),
                host=os.getenv("POSTGRES_HOST_SM3", "localhost"),
                port=os.getenv("POSTGRES_PORT_SM3", 5432)
            )
            schema = os.getenv("POSTGRES_SCHEMA_SM3", "public")
            
        else:
            raise ValueError(f"Unsupported database: {database}")
        self.cursor = self.connection.cursor(cursor_factory=RealDictCursor)
        
    
        # Set the schema (search_path)
        self.cursor.execute(f"SET search_path TO {schema};")
        
        
        
    def run_query(self, query, params=None):
        """Execute `query` and return its result as a dict, capping huge results at 10k rows."""
        if self.connection.closed:
            self.connect()
        try:
            # check if result length is greater than 1'000'000
            subquery = query.rstrip(";")
            
            self.cursor.execute(f"SELECT COUNT(*) FROM ({subquery}) AS subquery;", params)
            result_count = self.cursor.fetchone()["count"]  
            if result_count > 1000000:
                limit_query = f"SELECT * FROM ({subquery}) AS subquery ORDER BY 1 LIMIT 10000"
                self.cursor.execute(limit_query, params)
                col_ordered_by = self.cursor.description[0][0]
                return {'result_length': result_count, f'result_1000000': self.cursor.fetchall(), 'col_ordered_by': col_ordered_by}
            else:
                self.cursor.execute(query, params)
                if self.cursor.description:
                    return {'result_length': result_count, f'result': self.cursor.fetchall(), 'col_ordered_by': None}
                
        except Exception as e:
            return {"error": str(e)}

    def run_query_df(self, query, params=None):
        """Same as run_query, but returns a pandas DataFrame on success."""
        res = self.run_query(query, params)
        if "error" in res:
            return res
        else:
            return pd.DataFrame(res)

    def close(self):
        """Close the cursor and connection."""
        self.cursor.close()
        self.connection.close()


if __name__ == "__main__":
    # example usage
    agent = PostgresAgent()

    result = agent.run_query("""
        SELECT *
        FROM biomarker_edrn
        LIMIT 10
    """)
    print(result['result'])
    agent.close()
    