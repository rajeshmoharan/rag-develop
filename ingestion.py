from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain import text_splitter
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_tavily import TavilyMap, TavilyCrawl, TavilySearch, TavilyExtract, tavily_map
import  os
import  certifi
import  ssl
import  asyncio
from logger import  Colors,log_info,log_error,log_header,log_success,log_warning


load_dotenv()

ssl.create_default_context(cafile=certifi.where())
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

#hugging face embedding model imported here
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",show_progress=True)

#vector db use

tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5,max_breadth=20,max_pages=1000)
tavily_crawl = TavilyCrawl()

def chunk_urls(urls,chunk_size):
    """This function will do the urls into chunks and each chunk have multiple urls that the best way to handle"""
    chunks = []
    for i in range(0,len(urls),chunk_size):
        chunk = urls[i : i+chunk_size]
        chunks.append(chunk)
    return chunks

async def main():
    """ This is the main method logic will go here"""
    log_header("DOCUMENT INGESTION PIPELINE")

    log_info("Tavily Crawl Starting to Crawl documents",Colors.PURPLE)

    # res = tavily_crawl.invoke({
    #         "url": "https://python.langchain.com",
    #         "max_depth " : 1,
    #         "extract_depth" : "advanced"
    # })
    #
    # all_doc = [Document(page_content=result['raw_content'],metadata = {'source' : result['url']}) for result in res['results']]
    # print(all_doc)
    site_map = tavily_map.invoke("https://python.langchain.com")
    print(site_map)


if __name__ == "__main__":
    asyncio.run(main())