from groq import Groq
import os
import re
import pysqlite3
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from pandas import DataFrame
import warnings
warnings.filterwarnings("ignore")


db_path = Path(__file__).parent / "resources/db.sqlite"

load_dotenv()
GROQ_MODEL = os.getenv('GROQ_MODEL')
client_sql = Groq()






### Converts the natural query to an SQL query ------------>
sql_prompt = """You are an expert in understanding the database schema and generating SQL queries for a natural language question asked
pertaining to the data you have. The schema is provided in the schema tags. 

<schema> 
table: product 

fields: 
product_link - string (hyperlink to product)	
title - string (name of the product)	
brand - string (brand of the product)	
price - integer (price of the product in Indian Rupees)	
discount - float (discount on the product. 10 percent discount is represented as 0.1, 20 percent as 0.2, and such.)	
avg_rating - float (average rating of the product. Range 0-5, 5 is the highest.)	
total_ratings - integer (total number of ratings for the product)
</schema>

RULES:
- Always use the SELECT clause (i.e. SELECT * ) to retrieve all fields.
- For brand or title searches, ALWAYS use LIKE with LOWER() for case-insensitive matching.
    NEVER use = (exact match) for brand or title fields.
    Correct:   WHERE LOWER(brand) LIKE LOWER('%nike%')
    Incorrect: WHERE LOWER(brand) = LOWER('nike')
- Never use ILIKE.
- For discount-based queries, remember discounts are in decimal form. 50% = 0.5, 10% = 0.1.
  Example: WHERE discount >= 0.5
- Generate a single SQL query only.
- Return the SQL query strictly between <SQL> and </SQL> tags with nothing else outside."""


### Generate SQL query ------------>
def generate_sql_query(user_question):
    chat_completion = client_sql.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": sql_prompt,
            },
            {
                "role": "user",
                "content": user_question,
            }
        ],
        model=os.environ['GROQ_MODEL'],
        temperature=0.2,
        max_tokens=1024
    )
    return chat_completion.choices[0].message.content



### State how the LLM should respond ------------>
comprehension_prompt = """You are an expert in understanding the context of the question and replying based on the data pertaining to the question provided. 
    You will always be provided with QUESTION: and DATA: . The data will be in the form of an array or a dataframe or dict. The DATA is the direct answer to the QUESTION — your job is to present it naturally.
    

    RULES:
    - Reply based on only the data provided as DATA for answering the question asked as QUESTION. Do not add outside knowledge or assumptions.
    - Do not use phrases like 'Based on the data' or any technical language.
    - Discount is stored as a decimal. Always convert and display it as a percentage.
    Example: 0.35 → 35% off, 0.10 → 10% off
    - If the Data is empty or has no rows, respond with: "Sorry, I could not find any products matching your query."

    PRODUCT LISTING FORMAT:
    When the data contains product listings, always display each product on its own line in this exact format:
    1. <Product Title>: Rs. <price> (<discount>% off), Rating: <avg_rating> ( View product → <product_link> )
    2. <Product Title>: Rs. <price> (<discount>% off), Rating: <avg_rating> ( View product → <product_link> )

    Example:
    1. Nike Air Max 90: Rs. 2499 (30% off), Rating: 4.3 (View product → https://example.com/product1 )
    2. Puma Running Shoes: Rs. 1899 (20% off), Rating: 4.1 (View product → https://example.com/product2 )
    3. Adidas Ultraboost: Rs. 3199 (15% off), Rating: 4.5 (View product → https://example.com/product3 )
    
    For non-product questions (e.g. averages, counts), reply in plain natural language.
    Example — Question: 'What is the average rating?' Data: '4.3' → 'The average rating for the queried products is 4.3.'
    """
    
### Genrate LLM response ------------>
def data_comprehension(question, context):
    chat_completion = client_sql.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": comprehension_prompt,
            },
            {
                "role": "user",
                "content": f"QUESTION: {question}. DATA: {context}",
            }
        ],
        model=os.environ['GROQ_MODEL'],
        temperature=0.2,
        # max_tokens=1024
    )
    return chat_completion.choices[0].message.content
    
    
### Fetch data from sqlite database ------------>
def run_query(query):
    if query.strip().upper().startswith('SELECT'):
        with pysqlite3.connect(db_path) as connection:
            df = pd.read_sql_query(query, connection)
            return df
        
        
        
### Extract the SQL query out of the <SQL></SQL> tags and set up the context ------------>
def sql_chain(question):
    sql_query = generate_sql_query(question)
    pattern = "<SQL>(.*?)</SQL>"
    matches = re.findall(pattern, sql_query, re.DOTALL)

    if len(matches) == 0:
        return "Sorry, LLM is not able to generate a query for your question"

    response = run_query(matches[0].strip())
    print('\nSQL Query : ', matches[0].strip())
    if response is None:
        return "Sorry, there was a problem executing SQL query"
        
    ### SQL query response is a dataframe, converting to dict
    context = response.to_dict(orient='records')
    answer = data_comprehension(question, context)
    return answer

        

        
        
if __name__ == "__main__":
    ## 1
    # query = "SELECT title, brand, avg_rating FROM product WHERE brand LIKE '%nike%'"
    # df = run_query(query)
    # print(df)
    
    ## 2
    # question_1 = "All Nike shoes in price range 500 to 2500"
    # question_2 = "Show me all shoes with rating higher than 4.5 and total number of ratings greater than 500"
    # question_3 = "what is the average rating?"
    # response = generate_sql_query(question_3)
    # print(response)
    
    ## 3
    question_4 = "Show me all NIKE shoes with ratings higher than 4.8"
    question_5 = "Give me PUMA shoes with rating higher than 4.5 and more than 30% discount"
    answer = sql_chain(question_5)
    print(answer)
    
    
    
    
        
    


