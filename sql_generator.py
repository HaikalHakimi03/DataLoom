
import re
import sqlite3
import pandas as pd
import ollama
import sqlglot
from sqlglot import exp

MODEL = "qwen2.5:3b"


def generate_sql(question, df):

    columns = []

    for col, dtype in df.dtypes.items():
        columns.append(f"- {col}: {dtype}")

    schema = "\n".join(columns)

    prompt = f"""
You are an expert SQLite SQL developer.

The available table is named dataset.

Its schema is:
{schema}

User request:
{question}

Generate one valid SQLite SELECT query only.

Rules:
- Use only the dataset table.
- Use only columns in the provided schema.
- Do not generate INSERT, UPDATE, DELETE, DROP,
  ALTER, CREATE, PRAGMA or other write operations.
- Do not invent column names.
- Return SQL only.
- Do not use Markdown code fences.
"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    sql = response["message"]["content"].strip()

    # Remove Markdown code fences if returned
    sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.I)
    sql = re.sub(r"\s*```$", "", sql)

    return sql.strip()


def validate_sql(sql):

    try:
        statements = sqlglot.parse(
            sql,
            read="sqlite"
        )

        if len(statements) != 1 or statements[0] is None:
            return False, "Only one SQL statement is allowed."

        expression = statements[0]

        # Allow SELECT and read-only set operations
        allowed = (
            exp.Select,
            exp.Union,
            exp.Intersect,
            exp.Except
        )

        if not isinstance(expression, allowed):
            return False, "Only SELECT queries are allowed."

        # Restrict queries to the uploaded dataset
        tables = list(expression.find_all(exp.Table))

        if not tables:
            return False, "Query must reference the dataset table."

        for table in tables:
            if table.name.lower() != "dataset":
                return False, "Only the dataset table is allowed."

        return True, "SQL validation successful."

    except Exception as e:
        return False, f"Invalid SQL: {e}"


def execute_sql(sql, df):

    valid, message = validate_sql(sql)

    if not valid:
        raise ValueError(message)

    connection = sqlite3.connect(":memory:")

    try:
        df.to_sql(
            "dataset",
            connection,
            index=False,
            if_exists="replace"
        )

        result = pd.read_sql_query(
            sql,
            connection
        )

        return result

    finally:
        connection.close()
