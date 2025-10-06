import streamlit as st
import pandas as pd
import os
import mysql.connector
from mysql.connector import pooling
from dotenv import load_dotenv
from langchain_community.llms import LlamaCpp

# -----------------------
# Load env variables
# -----------------------
load_dotenv()
host = os.getenv("host")
password = os.getenv("password")
user = os.getenv("user")
database = os.getenv("database")

# -----------------------
# Connection Pool (faster than reconnecting)
# -----------------------
dbconfig = {
    "host": host,
    "user": user,
    "password": password,
    "database": database
}
pool = pooling.MySQLConnectionPool(pool_name="mypool", pool_size=5, **dbconfig)

# -----------------------
# Optimized LLaMA
# -----------------------
def get_llama(model_path: str):
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}")
        return None
    return LlamaCpp(
        model_path=model_path,
        n_ctx=512,                # smaller context
        n_threads=os.cpu_count(), # use all cores
        n_batch=256,              # faster batching
        n_gpu_layers=0,           # set -1 if GPU available
        temperature=0.3,
        top_p=0.55,
        repeat_penalty=1.1,
        max_tokens=256            # we only need short SQL queries
    )

llm = get_llama(r"models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")

# -----------------------
# Prompt Template
# -----------------------
def build_prompt(user_question: str) -> str:
    return f"""
You are an expert MySQL SQL query generator.

Schema:
| Column Name    | Data Type  |
|----------------|------------|
| act_value      | INT        |
| log_date       | DATETIME   |
| property_value | FLOAT      |
| device_property| VARCHAR    |
| device_id      | VARCHAR    |

Rules:
1. Use ONLY the schema above.
2. Ensure valid SQL syntax for MySQL.
3. Always end query with semicolon.
4. If no LIMIT requested, add LIMIT 50.
5. Answer ONLY with the SQL query, nothing else.

User request: {user_question}

SQL Query:
"""

def clean_sql(sql: str) -> str:
    sql = sql.replace("```", "").replace("sql", "").strip()
    sql = sql.strip('"').strip("'")
    if not sql.endswith(";"):
        sql += ";"
    if "limit" not in sql.lower():
        sql = sql[:-1] + " limit 50;"
    return sql

# -----------------------
# Streamlit UI
# -----------------------
st.title("⚡ Fast SQL Query Assistant (LLaMA + MySQL)")

user_question = st.text_input("Ask a question about your database:")

if user_question:
    with st.spinner("Generating SQL..."):
        prompt = build_prompt(user_question)
        sql_query = clean_sql(llm(prompt))
    
    st.subheader("Generated SQL Query")
    st.code(sql_query, language="sql")

    # Execute
    try:
        conn = pool.get_connection()
        cur = conn.cursor()
        cur.execute(sql_query)
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description]
        df = pd.DataFrame(rows, columns=columns)
        st.subheader("Query Results")
        st.dataframe(df)
    except Exception as e:
        st.error(f"Error executing query: {e}")
    finally:
        if conn.is_connected():
            cur.close()
            conn.close()
