import pandas as pd
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

### Create a Groq client
groq_client = Groq()

### Creating a chromadb client (in memory)
chroma_client = chromadb.Client()
collection_name_faq = 'faqs'

### Specific embedding function
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-mpnet-base-v2"
)

###  Path(__file__).parent is used to fetch the parent directory of the current file
faqs_path = Path(__file__).parent / "resources/faq_data.csv"


### Ingest FAQ embeddings with metadata into vectordb collection
def ingest_faq_data(path):
    if collection_name_faq not in [collection.name for collection in chroma_client.list_collections()]:
        print("Ingesting FAQ data into Chromadb collection...")
        collection = chroma_client.create_collection(
        name=collection_name_faq,
        embedding_function=ef
        )
        df = pd.read_csv(path)
        docs = df['question'].to_list()
        ### Metadata is usually a list of dictionaries or json objects
        metadata = [{'answer': ans} for ans in df['answer'].to_list()]
        ids = [f"id_{i}" for i in range(len(docs))]
        
        collection.add(
            documents=docs,
            metadatas=metadata,
            ids=ids
        )
        print(f"FAQ data was successfully ingested into Chromadb collection {collection_name_faq}...\n\n")
    else:
        print(f"Collection {collection_name_faq} already exists!\n")
        
    

### User query
def get_relevant_qa(query):
    collection = chroma_client.get_collection(
        name=collection_name_faq,
        embedding_function=ef
    )
    result = collection.query(
        query_texts=[query],
        n_results=2
    )
    return result

max_history = 6    ## ------------> Limit conversation history length

### Collecting metadata of the semantically matched FAQs
def faq_chain(query, history=None):
    history = (history or [])[-max_history:]    ## ------------> Keep only recent turns
    result = get_relevant_qa(query)
    context = "".join([r.get('answer') for r in result['metadatas'][0]])    ## ------------> This context will be given to the LLM
    answer = generate_answer(query, context, history)   ## ------------> Pass conversation history
    return answer


### Setting up the LLM
def generate_answer(query, context, history=None):
    
    if history:
        history_text = "\n".join(
            [f"{msg['role'].capitalize()}: {msg['content']}" for msg in history]
        )
    else:
        history_text = "No previous conversation."
    
    prompt = f'''
    You are a helpful, natural-sounding assistant for an e-commerce platform.
    Answer the user's LATEST question using the provided FAQ context.
    You may use the conversation history to understand follow-up questions, but base your answer strictly on the FAQ context only.

GUIDELINES:
    - Respond in a clear and human-like tone.
    - Use conversation history to resolve pronouns or follow-up references (e.g., "What about that?", "And for exchanges?").
    - Do NOT use history as a knowledge source. Use only the FAQ context below.
    - If the context does not contain enough information, say: "I do not have enough information to answer that."
    - Avoid sounding rigid or overly formal.

    CONVERSATION HISTORY:
    {history_text}

    FAQ CONTEXT:
    {context}

    LATEST QUESTION: {query}

    ANSWER:
    '''
    completion = groq_client.chat.completions.create(
        model=os.environ['GROQ_MODEL'],
        messages=[
            {
                'role': 'user',
                'content': prompt
            }
        ]
    )
    return completion.choices[0].message.content



if __name__ == '__main__':
    ingest_faq_data(faqs_path)
    # query = "what's your policy on defective products?"
    query = "Do you take cash as a payment option?"
    # result = get_relevant_qa(query)
    # print(result)
    answer = faq_chain(query)
    print(answer)
    