from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain import text_splitter
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

text_loader = TextLoader(file_path='medium_blog.txt')
doc = text_loader.load()


text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=500,
    chunk_overlap=100
)

split_doc = text_splitter.split_documents(documents=doc)
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
text = "This is a test document."
query_result = embedding.embed_query(text)
print(query_result)
