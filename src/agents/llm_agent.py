import os

from ollama import chat, Client
import ollama
import subprocess
import logging
import requests
import re
import dotenv
import json
from httpx import TimeoutException

from pydantic import BaseModel, field_validator

dotenv.load_dotenv()

logger = logging.getLogger(__name__)

class OllamaAgent:
    """Chat agent that talks to a locally running Ollama model and extracts the SQL query."""

    def __init__(self, model='llama2:7b', system_prompt='You are a helpful assistant.', no_think=False, formated_response=False):
        self.model = model
        self.system_prompt = system_prompt
        self.no_think = no_think
        self.formatted_response = formated_response
        self.history = [{"role": "system", "content": self.system_prompt}]

    def generate_one_answer(self, input: str) -> str:
        """Single-turn completion (no chat history) via Ollama's generate endpoint."""
        resp = ollama.generate(model=self.model, prompt=input)
        return resp['response']

    def get_llm_response(self, user_prompt) -> str:
        """Send `user_prompt` to the model, append it to the chat history, and return the extracted SQL (or 'unanswerable question')."""
        ollama_options = {}

        if isinstance(user_prompt, list):
            for prompt in user_prompt:
                self.history.append({"role": "user", "content": prompt})
        else:
            self.history.append({"role": "user", "content": user_prompt})
            
        ollama_options['temperature'] =  0.0

        logger.debug(f"Sending request to Ollama with model: {self.model} and options: {ollama_options}")

        chat_kwargs = {"model": self.model, "messages": self.history, "options": ollama_options}
        if self.no_think:
            chat_kwargs["think"] = False
        if self.formatted_response:
            chat_kwargs["format"] = {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string"
                    }
                },
                "required": ["sql"]
            }

        try:
            chat_response = Client(timeout=60).chat(**chat_kwargs)
        except TimeoutException:
            logger.error("Request to Ollama timed out, retrying with 3min timeout")
            try:
                chat_response = Client(timeout=60*3).chat(**chat_kwargs)
            except TimeoutException:
                logger.error("Request to Ollama timed out again after retrying with 3min timeout")
                self.history.append({'error': 'API_Timeout'})
                return None

        data = chat_response['message']['content']  # Fallback to raw content if JSON parsing fails
        logger.debug(f"Chat finished with reason: {chat_response.get('done_reason')}")
        logger.debug(f"Raw LLM Response:\n{data}")
        
        # get sql from dict 
        if self.formatted_response:
            try:
                if isinstance(data, dict):
                    data = data.get("sql")
                # if it's a string, try to parse it
                parsed = json.loads(data)
                if isinstance(parsed, dict):
                    data = parsed.get("sql")
            except json.JSONDecodeError as e:
                logger.error(f"Error parsing SQL from content: {e}")
            except Exception as e:
                logger.error(f"Unexpected error while extracting SQL: {e}")
    
        data = remove_thinking(data)
        if 'unanswerable' in data.lower():
            logger.debug('Unanswerable question detected in LLM response')
            self.history.append({"role": "assistant", "content": data})
            return 'unanswerable question'
        
        sql_query = extract_sql_query(data)
        logger.debug(f"Extracted SQL query:\n{sql_query}")

        self.history.append({"role": "assistant", "content": data})
        return sql_query

    def pull_model(self, model_name):
        """Pull a model into the ollama docker container."""
        try:
            result = subprocess.run(
                ["docker", "exec", "ollama", "ollama", "pull", model_name],
                check=True,
                capture_output=True,
                text=True
            )
            print("Output:\n", result.stdout)
        except subprocess.CalledProcessError as e:
            print("Error:\n", e.stderr)


        
class SwissAIResearchPlatformAgent:
    """Chat agent that talks to a model hosted on the SwissAI research platform API."""

    def __init__(self, model, system_prompt, no_think=False, formated_response=False):
        self.model = model
        self.system_prompt = system_prompt
        self.no_think = no_think
        self.formatted_response = formated_response
        self.history = [{"role": "system", "content": self.system_prompt}]

    def get_llm_response(self, user_prompt) -> str:
        """Send `user_prompt` to the model, append it to the chat history, and return the extracted SQL (or 'unanswerable question')."""
        if isinstance(user_prompt, list):
            for prompt in user_prompt:
                self.history.append({"role": "user", "content": prompt})
        else:
            self.history.append({"role": "user", "content": user_prompt})
            
        
        logger.debug(f"Sending request to SwissAIResearchPlatform with model: {self.model}")
        
        if self.formatted_response:
            data = self.chat_response_formatted(model=self.model, 
                             messages=self.history)
        else:
            data = self.chat_response(model=self.model, 
                                messages=self.history)
            
        # remove thinking part 
        if data is None or data == '':
            return None
        
        data = remove_thinking(data)
        
        logger.debug(f"LLM Response (removed thinking, formatted: {self.formatted_response}):\n{data}")
        
        if 'unanswerable' in data.lower():
            logger.debug('Unanswerable question detected in LLM response')
            self.history.append({"role": "assistant", "content": data})
            return 'unanswerable question'
        
        sql_query = extract_sql_query(data)
        logger.debug(f"Extracted SQL query:\n{sql_query}")

        self.history.append({"role": "assistant", "content": data})
        return sql_query

    
    def chat_response(self, model, messages) -> str:
        """Call the SwissAI chat completions endpoint and return the raw message content."""
        json_info = {
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": 0
            }
                    
        try:
            response = requests.post(
                "https://api.swissai.svc.cscs.ch/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {os.environ.get('CSCS_SERVING_API')}"
                },
                json=json_info,
                timeout=60
            )
        except requests.exceptions.Timeout:
            logger.error("Request to SwissAI API timed out")
            
            # tr wiht longer timeout
            try:
                response = requests.post(
                    "https://api.swissai.svc.cscs.ch/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {os.environ.get('CSCS_SERVING_API')}"
                    },
                    json=json_info,
                    timeout=60*3
                )
            except requests.exceptions.Timeout:
                logger.error("Request to SwissAI API timed out again after retrying with 3min timeout")
                self.history.append({'error':'API_Timeout'})
                return None
            
        logger.debug(f"Sent request to SwissAIResearchPlatform with model: {model}")
        logger.debug(response.text)
        try:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            
        except ValueError as e:
            logger.error(f"Error parsing JSON response: {e}")
            return None 
        
        return content


    def chat_response_formatted(self, model, messages) -> str:
        """Call the SwissAI chat completions endpoint with a JSON schema constraining the response to {"sql": ...}."""
        json_info = {
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "sql_response",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "sql": {
                                "type": "string"
                            }
                        },
                        "required": ["sql"]
                    }
                }
            }
        }
        if self.no_think: 
            json_info["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            response = requests.post(
                "https://api.swissai.svc.cscs.ch/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {os.environ.get('CSCS_SERVING_API')}"
                },
                json=json_info,
                timeout=60
            )
        except requests.exceptions.Timeout:
            logger.error("Request to SwissAI API timed out")
            # try wiht longer timeout
            try:
                response = requests.post(
                    "https://api.swissai.svc.cscs.ch/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {os.environ.get('CSCS_SERVING_API')}"
                    },
                    json=json_info,
                    timeout=60*3
                )
            except requests.exceptions.Timeout:
                logger.error("Request to SwissAI API timed out again after retrying with longer timeout")
                self.history.append({'error':'API_Timeout'})
                return None
            
            
        logger.debug(f"Sent request to SwissAIResearchPlatform with model: {model}")
        logger.debug(response.text)
        

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except ValueError as e:
            logger.error(f"Error parsing JSON response: {e}")
            return None
        except KeyError as e:
            logger.error(f"Expected key choices not found in response: {e}")
            return None
        
        
        if response.status_code != 200:
            logger.error(f"Error in response from SwissAIResearchPlatform: {response.text}")
            logger.error(f"Request payload: {json_info}")
            logger.error(f"Response status code: {response.status_code}")
            logger.error(f"Response headers: {response.headers}")
            return None

        if content is None:
            logger.error("No content found in SwissAIResearchPlatform response")
            return None
        # content may already be a dict or a JSON string. Handle both.
        try:
            if isinstance(content, dict):
                return content.get("sql")
            # if it's a string, try to parse it
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return parsed.get("sql")
            # fallback: return original content
            return content
        
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing SQL from content: {e}")
            return content
        except Exception as e:
            logger.error(f"Unexpected error while extracting SQL: {e}")
            return content
        

def remove_thinking(text):
    """Remove thinking/reasoning tags from LLM response."""
    patterns = [
        r'^.*?</think>',  # Remove everything before and including </think>
        r'<think>.*?</think>',
        r'<reasoning>.*?</reasoning>',
        r'<analysis>.*?</analysis>',
        r'<thought>.*?</thought>',
        r'```thinking[\s\S]*?```',
        # Remove the marker '<|end|>' and everything that follows
        r'<\|end\|>.*'
    ]
    text_processed  = text
    try:
        for pattern in patterns:
            text_processed = re.sub(pattern, '', text_processed, flags=re.DOTALL | re.IGNORECASE)
    except Exception as e:
        logger.error(f"Error while removing thinking tags: {e}")
    
    if text_processed:
        return text_processed.strip()
    else:
        return text.strip()


def extract_sql_query(LLM_res):
    """Pull a SQL query out of a raw LLM response, stripping code fences/backticks if present."""
    SQL_query = LLM_res
    if 'sql' in SQL_query:
        logging.debug('Extract SQL Query from the response')
        # Extract the SQL query between ```sql and ```
        match = re.search(r'```sql(.*?)```', SQL_query, re.DOTALL)
        if match:
            SQL_query = match.group(1).strip()
            
    if '```' in SQL_query:
        logging.debug('Extract SQL Query from the response')

        # Extract the SQL query between ``` and ```
        match = re.search(r'```(.*?)```', SQL_query, re.DOTALL)
        if match:
            SQL_query = match.group(1).strip()

    elif '`' in SQL_query:
        logging.debug('Extract SQL Query from the response')

        # Extract the SQL query between ` and `
        match = re.search(r'`(.*)`', SQL_query, re.DOTALL)
        if match:
            SQL_query = match.group(1).strip()
            
    if "'''" in SQL_query:
        logging.debug('Extract SQL Query from the response')

        # Extract the SQL query between ``` and ```
        match = re.search(r"'''(.*)'''", SQL_query, re.DOTALL)
        if match:
            SQL_query = match.group(1).strip()
            
    if SQL_query.endswith("'''"):
        SQL_query = SQL_query[:-3].strip()
            
        
    # Check if the SQL query contains 'SELECT' and ends with ';'
    if 'SELECT' in SQL_query and ';' in SQL_query:
        logging.debug('Extracting SQL query starting with SELECT and ending with ;')
        # Extract the part of the query starting with SELECT and ending with ;
        match = re.search(r'(SELECT.*?;)', SQL_query, re.DOTALL | re.IGNORECASE)
        if match:
            SQL_query = match.group(1).strip()
    
    SQL_query = SQL_query.strip()
    return SQL_query 


def is_model_available(model_name):
    """SwissAI models ('org/model') are assumed available; Ollama models are checked against the local daemon."""
    if '/' in model_name:
        return True
    
    else:
        try:
            response = requests.get("http://localhost:11434/api/tags")
            response.raise_for_status()
            models = response.json().get("models", [])
            return any(m["name"] == model_name for m in models)
        except requests.RequestException as e:
            print("Error querying Ollama:", e)
            return False



class LLMResponse(BaseModel):
    """Pydantic model that extracts a SQL query out of a raw LLM response string."""
    raw_content: str
    
    @field_validator('raw_content', mode='before')
    @classmethod
    def extract_sql(cls, v):
        if not isinstance(v, str):
            return v
            
        # Try different SQL extraction patterns
        patterns = [
            r'```sql(.*?)```',
            r'```(.*?)```',
            r'`([^`]+)`',
            r"'''(.*)'''",
            r'(SELECT.*?;)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, v, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        return v.strip()
    
    sql_query: str = ""
    
    def __init__(self, **data):
        super().__init__(**data)
        self.sql_query = self.raw_content
        
        
if __name__ == "__main__":
    # example usage of the raw ollama chat client
    chat_response = chat(model='llama3.3:70b',
                         messages=[{"role": "system", "content": 'You are a helpful assistant.'},
                                   {"role": "user", "content": 'I need some help with a question.'}])

    print(chat_response)
    