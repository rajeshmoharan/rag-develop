from importlib.metadata import metadata

from dotenv import load_dotenv
from langchain_chroma import Chroma

from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain import text_splitter
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_tavily import TavilyMap, TavilyCrawl, TavilySearch, TavilyExtract, tavily_map
import  os
import  certifi
import  ssl
import  asyncio
from logger import  Colors,log_info,log_error,log_header,log_success,log_warning
from  typing import  List,Union,Any,Dict
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain import hub

load_dotenv()

def llm_model():
    llm = ChatGroq(
        model='llama-3.3-70b-versatile',
        temperature=0.7
    )
    return  llm

ssl.create_default_context(cafile=certifi.where())
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

def embeeding_model():
    # hugging face embedding model imported here
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", show_progress=True)
    return  embeddings

#vector db use

tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5,max_breadth=20,max_pages=1000)
tavily_crawl = TavilyCrawl()
embedding = embeeding_model()
chroma = Chroma(persist_directory="chroma_db", embedding_function=embedding)

def chunk_urls(urls,chunk_size):
    """This function will do the urls into chunks and each chunk have multiple urls that the best way to handle"""
    chunks = []
    for i in range(0,len(urls),chunk_size):
        chunk = urls[i : i+chunk_size]
        chunks.append(chunk)
    return chunks

async def batch_extract(urls,batch_no):
    """this function will extract data from batch"""
    try:
        docs = await tavily_extract.ainvoke(input={'urls' : urls})
        log_success(f"tavily extraction successfully")
        return docs
    except Exception:
        print("unable to batch extract right now, please try later...!")

async def async_extract(urls_batches):
    """ this funciton will take urls batches and extract """
    tasks = [batch_extract(batch, i+1) for i,batch in enumerate(urls_batches)]
    results = await  asyncio.gather(*tasks,return_exceptions=True)

    all_pages = []
    failed_batch = 0
    for result in results:
        if isinstance(result,Exception):
            failed_batch += 1
        else:
            for extracted_page in result['results']:
                document = Document(
                    page_content=extracted_page['raw_content'],
                    metadata = {'source' : extracted_page['url']}
                )
                all_pages.append(document)
    return all_pages


async def index_documents_async(documents: List[Document], batch_size: int = 50):
    """Process documents in batches asynchronously."""
    # Create batches
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    # Process all batches concurrently
    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await chroma.aadd_documents(batch)
            log_success(
                f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
            )
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False
        return True

    # Process batches concurrently
    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Count successful batches
    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed {successful}/{len(batches)} batches successfully"
        )


def run_llm(query):

    embeddings = embeeding_model()
    chat = llm_model()
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory="chroma_db"
    )

    retriever = vectorstore.as_retriever()
    qa_chain = hub.pull('langchain-ai/retrieval-qa-chat')
    stuff_chain = create_stuff_documents_chain(llm=chat,prompt=qa_chain)
    retrieval_chain = create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=stuff_chain
    )
    result = retrieval_chain.invoke({"input": query})
    return result


async def main():
    log_header("DOCUMENT INGESTION PIPELINE")
    log_info("Tavily Crawl Starting to Crawl documents", Colors.PURPLE)

    site_map = tavily_map.invoke("https://python.langchain.com")
    url_batches = chunk_urls(urls=list(site_map['results']), chunk_size=5)

    log_info(f"URL batches created: {len(site_map['results'])} total -> {len(url_batches)} batches")

    all_docs = await async_extract(urls_batches=url_batches)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_info("Documents split successfully")

    await index_documents_async(splitted_docs)

    # result = run_llm(query="Langchain created by whom?")
    # print(result)


if __name__ == "__main__":
    query = "LangChain created by whom?"
    result = run_llm(query)
    print(result)
