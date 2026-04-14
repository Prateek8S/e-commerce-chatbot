import streamlit as st
from router import router
from faq import ingest_faq_data, faq_chain
from pathlib import Path
from sql import sql_chain
import warnings
warnings.filterwarnings("ignore")


faqs_path = Path(__file__).parent / "resources/faq_data.csv"
ingest_faq_data(faqs_path)    ## ------------> ingesting the FAQ data into vector DB


### Routing the query
def ask(query, history):
    route = router(query).name
    if route == 'faq':
        return faq_chain(query, history)    ## ------------> Passing the conversation history as well
    elif route == 'sql':
        return sql_chain(query)
    else:
        return f"Route '{route}' has not been implemented yet"



### Create the interface
st.title("E-commerce Bot")

query = st.chat_input("Write your query")


### Store conversation history
##  if any conversation has not been stored previously then initialize an empty array to begin storing the conversation history
if "messages" not in st.session_state:
    st.session_state["messages"] = []


for message in st.session_state.messages:
    with st.chat_message(message['role']):    ## ------------> Based on the role(user/assistant) display the message content
        st.markdown(message['content'])

if query:
    with st.chat_message("user"):
        st.markdown(query)
    st.session_state.messages.append({"role":"user", "content":query})     ## ------------> This is the default structure of messages that LLM will consume

    ## Pass current history (excluding the just-added message) to ask()
    history = st.session_state.messages[:-1]
    response = ask(query, history)

    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})