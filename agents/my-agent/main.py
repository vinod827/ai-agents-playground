from dataclasses import dataclass

from langchain_core import embeddings  # pyright: ignore[reportMissingImports]
from langchain_core.tools import create_retriever_tool  # pyright: ignore[reportMissingImports]
import requests  # pyright: ignore[reportMissingModuleSource]

from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]

from langchain.agents import create_agent  # pyright: ignore[reportMissingImports]
from langchain.tools import tool, ToolRuntime  # pyright: ignore[reportMissingImports]
from langchain.chat_models import init_chat_model  # pyright: ignore[reportMissingImports]
from langchain_aws.chat_models import ChatBedrock  # pyright: ignore[reportMissingImports]
from langchain_aws import BedrockEmbeddings  # pyright: ignore[reportMissingImports]
from langgraph.checkpoint.memory import InMemorySaver  # pyright: ignore[reportMissingImports]

from langchain_community.vectorstores import FAISS  # pyright: ignore[reportMissingImports]



load_dotenv()


#embeddings = BedrockEmbeddings(model_id='amazon.nova-2-multimodal-embeddings-v1:0') # amazon.nova-2-multimodal-embeddings-v1:0
embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v2:0")

texts = [
    'my name is vinod kumar',
    'im 40 year old',
    'i like apple',
    'i like macbooks',
    'I like cycling'
]


vector_store = FAISS.from_texts(texts, embedding = embeddings)
print(vector_store.similarity_search('Which fruit I like', k=7))

retriever = vector_store.as_retriever(search_kwargs={'k': 7})
retriever_tool = create_retriever_tool(retriever, name = 'kb_search', description = 'Search the small knowledge base for the information')


@dataclass
class Context:
    user_id: str


@dataclass
class ResponseFormat:
    summary: str
    temperature_celius: float
    temperature_fahrenheit: float
    humidity: float


@tool('locate_user', description="Look up a user's city based on the context")
def locate_user(runtime: ToolRuntime[Context]):
    match runtime.context.user_id:
        case 'ABC123':
            return 'India'
        case 'XYZ123':
            return 'Singapore'
        case 'ABCXYZ123':
            return 'London'
        case _:
            return 'Unknown'

@tool('get_weather', description='Return weather information for a given city', return_direct=False)
def get_weather(city: str):
    response = requests.get(f'https://wttr.in/{city}?format=j1')
    return response.json()


model = ChatBedrock(
     model_id='amazon.nova-micro-v1:0',
     temperature = 0.1
)

checkpointer = InMemorySaver()

SYSTEM_PROMPT = """
You are a helpful assistant.

Rules:
1. Always use the kb_search retriever tool first.
2. Use get_weather only if the user explicitly asks about weather.
3. If weather is NOT requested:
   - summary: answer user question from retrieved context
   - temperature_celius: null
   - temperature_fahrenheit: null
   - humidity: null
4. Always return a ResponseFormat JSON object with all fields.
"""

agent = create_agent(
    model = model,
    tools = [get_weather, locate_user, retriever_tool],
    system_prompt = SYSTEM_PROMPT,
    checkpointer = checkpointer,
    context_schema = Context,
    response_format = ResponseFormat
)

config = { 'configurable': { 'thread_id' : 1 } }


response = agent.invoke({
    'messages': [
        {
            'role': 'user',
            'content': 'What do I like in sports'
        }
    ]},
    config = config,
    context = Context(user_id = 'ABC123')
)




# model = ChatBedrock(
#     model_id='amazon.nova-micro-v1:0',
#     temperature = 0.1
# )

# for chunk in model.stream('hello, what is the difference between Large Language Model and Small Language Model'):
#     print(chunk.text, end='', flush=True)

print(response['structured_response'])
print(response['structured_response'].summary)
print(response['structured_response'].temperature_celius)