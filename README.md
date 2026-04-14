# E-Commerce Chatbot — Gen AI RAG Project using LLama 3.3 and Groq

An intelligent chatbot for e-commerce platforms that understands user intent in real time and responds with accurate, context-aware answers. It combines semantic search (RAG) for FAQs with natural-language-to-SQL for live product queries — all wrapped in a conversational Streamlit interface.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Chat_UI-red)
![LLM](https://img.shields.io/badge/LLM-LLama_3.3_70B-green)
![Groq](https://img.shields.io/badge/Inference-Groq-orange)

---

## Simple Architecture Diagram
![simple architecture diagram of the e-commerce chatbot](app/resources/Flowchart2.png)



## How It Works

### 1. Intent Classification — Semantic Router

Every incoming message is classified in real time by a **Semantic Router** using the `BAAI/bge-large-en-v1.5` sentence encoder. Based on similarity to a set of reference utterances, the router assigns the query to one of two intents:

- **`faq`** — policy or general information questions (e.g., *"What is your return policy?"*)
- **`sql`** — product search or data queries (e.g., *"Show me Nike shoes under Rs. 3000 with at least 4-star rating"*)

If neither intent matches above the confidence threshold (0.45), the chatbot gracefully declines.


## High-level Architecture Diagram
![High-level architecture diagram of the e-commerce chatbot](app/resources/Workflow_diagram.png)



### 2. FAQ Pipeline — RAG with ChromaDB

FAQ questions and answers are ingested from a CSV file into a **ChromaDB** vector collection at startup, embedded using the `all-mpnet-base-v2` sentence-transformer model. When an FAQ intent is detected:

1. The user query is semantically matched against stored FAQ questions (top-2 retrieval).
2. The matched answers form a context block.
3. This context, along with the conversation history (last 6 turns), is sent to **LLama 3.3 70B** via the **Groq** API to generate a natural, grounded response.

The LLM is instructed to use history only for resolving follow-ups (pronouns, references) — never as a knowledge source — ensuring answers stay faithful to the FAQ data.

### 3. Product Query Pipeline — Text-to-SQL

When a product-related intent is detected, the chatbot converts the natural language question into a SQL query:

1. The LLM receives the question along with the database schema and generates a `SELECT` query (wrapped in `<SQL>` tags).
2. The query is extracted, validated (must be a `SELECT`), and executed against a **SQLite** database containing product data scraped from Flipkart.
3. The result set is passed back to the LLM, which formats it into a human-readable product listing with prices, discounts, ratings, and direct product links.

**Database schema** (`product` table): `product_link`, `title`, `brand`, `price`, `discount`, `avg_rating`, `total_ratings`

### 4. Conversation Memory

The Streamlit session state maintains a rolling conversation history so follow-up questions work naturally (e.g., *"What about exchanges?"* after asking about returns). History is capped at the 6 most recent turns to keep prompts focused.

---

## Project Structure

```
app/
  main.py            # Streamlit UI + orchestration (routes queries, manages history)
  router.py          # Semantic Router setup (intent classification)
  faq.py             # FAQ ingestion into ChromaDB + RAG chain
  sql.py             # Text-to-SQL generation + query execution + response formatting
  resources/
    faq_data.csv     # FAQ question-answer pairs (10-15 entries)
    db.sqlite        # SQLite product database (scraped from Flipkart)
requirements.txt     # Python dependencies
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | LLama 3.3 70B Versatile |
| Inference API | Groq |
| Intent Classification | Semantic Router + BAAI/bge-large-en-v1.5 |
| Vector Store (FAQ) | ChromaDB (in-memory) |
| FAQ Embeddings | all-mpnet-base-v2 (Sentence Transformers) |
| Database | SQLite (product catalog) |
| Frontend | Streamlit (chat interface) |
| Language | Python 3.10+ |

---

## Setup & Execution

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Configure environment variables**

Create a `.env` file inside the `app/` folder:

```
GROQ_API_KEY=<your-groq-api-key>
GROQ_MODEL=llama-3.3-70b-versatile
```

You can get a free API key from [console.groq.com](https://console.groq.com).


**3. Create your own data**

Create a faq_data.csv and populate your SQLite database with product data scraped from Flipkart.
For privacy reasons, the original faq_data.csv and db.sqlite have been removed from the resources folder.


**4. Run the app**

```bash
streamlit run app/main.py
```

The chatbot will open in your browser. On first launch, FAQ data is automatically ingested into ChromaDB.

---

## Sample Queries

**FAQ intent:**
- "What is your return policy?"
- "Do you accept cash on delivery?"
- "How can I track my order?"

**Product (SQL) intent:**
- "Show me top 5 Nike shoes under Rs. 3500"
- "Puma shoes with more than 30% discount and rating above 4.5"
- "What Reebok running shoes are available in size 8?"

---

## Architecture Diagram

```
User Query
    |
    v
[Semantic Router] ── bge-large-en-v1.5 encoder
    |          |
    v          v
  "faq"      "sql"
    |          |
    v          v
[ChromaDB]  [LLM: Text-to-SQL]
 top-2 RAG      |
    |          [SQLite DB]
    v            |
[LLM + History] [LLM: Format Results]
    |            |
    v            v
    Streamlit Chat Response
```


---
---


**License:** This software is licensed under the MIT License. However, commercial use of this software is strictly prohibited without prior written permission from the author. Attribution must be given in all copies or substantial portions of the software.
