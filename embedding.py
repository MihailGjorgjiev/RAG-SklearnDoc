import asyncio
import aiohttp
import weaviate
from weaviate.classes.config import Property, DataType, Configure
from weaviate.classes.query import Filter
from weaviate.classes.data import DataObject
import json
import hashlib
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from datetime import datetime
import time
import re
from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("embedding_pipeline.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)





@dataclass
class DocumentChunk:
    content: str
    title: str
    url: str
    section: str
    subsection: Optional[str]
    doc_type: str
    chunk_index: int
    total_chunks: int
    word_count: int
    char_count: int
    created_at: str
    content_hash: str




class SklearnDocumentProcessor:
    """Processes sklearn documentation for embedding"""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        )

    def extract_content_from_html(self, html_content: str, url: str) -> Dict[str, str]:
        soup = BeautifulSoup(html_content, "html.parser")

        for element in soup.find_all(
            ["nav", "footer", "header", "aside", ".sidebar", ".toctree-wrapper"]
        ):
            element.decompose()

        for script in soup(["script", "style"]):
            script.decompose()

        # Extract title
        title = ""
        title_tag = soup.find("title")
        if title_tag:
            title = title_tag.get_text().strip()
        elif soup.find("h1"):
            title = soup.find("h1").get_text().strip()

        # Extract main content
        main_content = ""
        content_selectors = [
            ".main-content",
            ".document",
            ".body",
            "main",
            '[role="main"]',
            ".content",
        ]

        content_div = None
        for selector in content_selectors:
            content_div = soup.select_one(selector)
            if content_div:
                break

        if not content_div:
            content_div = soup.find("body")

        if content_div:
            main_content = content_div.get_text(separator=" ", strip=True)

        # Extract section information
        section = self._extract_section_info(soup, url)
        doc_type = self._classify_document_type(url, title, main_content)

        return {
            "title": title,
            "content": main_content,
            "section": section,
            "doc_type": doc_type,
            "url": url,
        }

    def _extract_section_info(self, soup: BeautifulSoup, url: str) -> str:
        breadcrumb = soup.find(
            ["nav", "ol", "ul"], {"class": ["breadcrumb", "breadcrumbs"]}
        )
        if breadcrumb:
            return " > ".join(
                [item.get_text().strip() for item in breadcrumb.find_all(["a", "li"])]
            )


        path_parts = urlparse(url).path.strip("/").split("/")
        if len(path_parts) > 1:
            return " > ".join(path_parts[:-1])

        return "General"

    def _classify_document_type(self, url: str, title: str, content: str) -> str:
        url_lower = url.lower()
        title_lower = title.lower()
        content_lower = content.lower()

        if "api" in url_lower or "reference" in url_lower:
            return "API Reference"
        elif "tutorial" in url_lower or "example" in url_lower:
            return "Tutorial/Example"
        elif "guide" in url_lower or "user_guide" in url_lower:
            return "User Guide"
        elif "install" in title_lower or "installation" in title_lower:
            return "Installation"
        elif any(
            keyword in content_lower
            for keyword in ["class ", "def ", "function", "parameter"]
        ):
            return "API Documentation"
        else:
            return "General Documentation"

    def create_chunks(self, document_data: Dict[str, str]) -> List[DocumentChunk]:
        content = document_data["content"]

        if not content.strip():
            return []

        chunks = self.text_splitter.split_text(content)
        document_chunks = []

        for i, chunk_content in enumerate(chunks):
            if not chunk_content.strip():
                continue

            content_hash = hashlib.md5(chunk_content.encode()).hexdigest()

            
            subsection = self._extract_subsection_from_chunk(chunk_content)

            chunk = DocumentChunk(
                content=chunk_content.strip(),
                title=document_data["title"],
                url=document_data["url"],
                section=document_data["section"],
                subsection=subsection,
                doc_type=document_data["doc_type"],
                chunk_index=i,
                total_chunks=len(chunks),
                word_count=len(chunk_content.split()),
                char_count=len(chunk_content),
                created_at=datetime.now().isoformat(),
                content_hash=content_hash,
            )
            document_chunks.append(chunk)

        return document_chunks

    def _extract_subsection_from_chunk(self, chunk_content: str) -> Optional[str]:
        
        lines = chunk_content.split("\n")
        for line in lines[:3]:  
            line = line.strip()
            if line and (line.isupper() or line.startswith("#")):
                return line.replace("#", "").strip()
        return None
    


class WeaviateManager:
    
    def __init__(self, host: str = "localhost", port: int = 8080):
        self.client = weaviate.connect_to_local(
            host=host,
            port=port
        )
        self.collection_name = "SklearnDocumentation"
        self._setup_collection()
    
    def _setup_collection(self):
        try:
            if self.client.collections.exists(self.collection_name):
                self.client.collections.delete(self.collection_name)
                logger.info(f"Deleted existing collection: {self.collection_name}")
            
            self.collection = self.client.collections.create(
                name=self.collection_name,
                description="Sklearn documentation chunks with embeddings",
                vectorizer_config=Configure.Vectorizer.none(), 
                properties=[
                    Property(name="content", data_type=DataType.TEXT, description="The actual text content of the chunk"),
                    Property(name="title", data_type=DataType.TEXT, description="Document title"),
                    Property(name="url", data_type=DataType.TEXT, description="Source URL"),
                    Property(name="section", data_type=DataType.TEXT, description="Document section"),
                    Property(name="subsection", data_type=DataType.TEXT, description="Document subsection"),
                    Property(name="doc_type", data_type=DataType.TEXT, description="Type of documentation"),
                    Property(name="chunk_index", data_type=DataType.INT, description="Index of chunk within document"),
                    Property(name="total_chunks", data_type=DataType.INT, description="Total chunks in document"),
                    Property(name="word_count", data_type=DataType.INT, description="Word count of chunk"),
                    Property(name="char_count", data_type=DataType.INT, description="Character count of chunk"),
                    Property(name="created_at", data_type=DataType.TEXT, description="Creation timestamp"),
                    Property(name="content_hash", data_type=DataType.TEXT, description="Hash of content for deduplication"),
                ]
            )
            logger.info(f"Created Weaviate collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Error setting up collection: {e}")
            
            self.collection = self.client.collections.get(self.collection_name)
    
    def chunk_exists(self, content_hash: str) -> bool:
        try:
            response = self.collection.query.fetch_objects(
                limit=1,
                where=Filter.by_property("content_hash").equal(content_hash)
            )
            return len(response.objects) > 0
        except Exception as e:
            logger.error(f"Error checking chunk existence: {e}")
            return False
    
    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> bool:
        try:
            objects_to_insert = []
            
            for chunk, embedding in zip(chunks, embeddings):
                properties = {
                    "content": chunk.content,
                    "title": chunk.title,
                    "url": chunk.url,
                    "section": chunk.section,
                    "subsection": chunk.subsection,
                    "doc_type": chunk.doc_type,
                    "chunk_index": chunk.chunk_index,
                    "total_chunks": chunk.total_chunks,
                    "word_count": chunk.word_count,
                    "char_count": chunk.char_count,
                    "created_at": chunk.created_at,
                    "content_hash": chunk.content_hash
                }
                
                data_object = DataObject(
                    properties=properties,
                    vector=embedding
                )
                objects_to_insert.append(data_object)
            
            if objects_to_insert:
                response = self.collection.data.insert_many(objects_to_insert)
                
                if response.has_errors:
                    logger.error(f"Some objects failed to insert: {response.errors}")
                
                logger.info(f"Successfully processed {len(objects_to_insert)} chunks for Weaviate")
            
            return True
        except Exception as e:
            logger.error(f"Error adding chunks to Weaviate: {e}")
            return False
    
    def get_stats(self) -> Dict[str, int]:
        try:
            response = self.collection.aggregate.over_all(total_count=True)
            total_count = response.total_count
            
            stats = {"total_chunks": total_count}
            
            doc_type_response = self.collection.aggregate.over_all(
                group_by="doc_type"
            )
            
            for group in doc_type_response.groups:
                stats[f"doc_type_{group.grouped_by.value}"] = group.total_count
            
            return stats
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {"error": str(e)}
    
    def close(self):
        self.client.close()



class EmbeddingPipeline:
    
    def __init__(self, weaviate_host: str = "localhost", weaviate_port: int = 8080, max_concurrent: int = 5):
        self.processor = SklearnDocumentProcessor()
        self.weaviate = WeaviateManager(weaviate_host, weaviate_port)
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url="http://localhost:11434"
        )
        self.max_concurrent = max_concurrent
        self.semaphore = asyncio.Semaphore(max_concurrent)
        
        self.stats = {
            'processed': 0,
            'failed': 0,
            'chunks_created': 0,
            'chunks_stored': 0,
            'start_time': None
        }
    
    async def fetch_url_content(self, session: aiohttp.ClientSession, url: str) -> Tuple[str, Optional[str]]:
        async with self.semaphore:
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as response:
                    if response.status == 200:
                        content = await response.text()
                        return url, content
                    else:
                        logger.warning(f"HTTP {response.status} for {url}")
                        return url, None
            except Exception as e:
                logger.error(f"Error fetching {url}: {e}")
                return url, None
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                batch_embeddings = self.embeddings.embed_documents(batch)
                embeddings.extend(batch_embeddings)
                logger.info(f"Generated embeddings for batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
                time.sleep(0.1)  
            except Exception as e:
                logger.error(f"Error generating embeddings for batch: {e}")
                
                embeddings.extend([[0.0] * 768 for _ in batch])  #768 is embedding size of nomic_text_embed
        
        return embeddings
    
    async def process_urls(self, urls: List[str]) -> None:
        self.stats['start_time'] = time.time()
        logger.info(f"Starting to process {len(urls)} URLs")
        
        connector = aiohttp.TCPConnector(limit=self.max_concurrent)
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = [self.fetch_url_content(session, url) for url in urls]
            results = await asyncio.gather(*tasks, return_exceptions=True)
        
        all_chunks = []
        successful_fetches = 0
        
        for result in results:
            if isinstance(result, Exception):
                self.stats['failed'] += 1
                continue
            
            url, content = result
            if content is None:
                self.stats['failed'] += 1
                continue
            
            successful_fetches += 1
            
            try:
                document_data = self.processor.extract_content_from_html(content, url)
                chunks = self.processor.create_chunks(document_data)
                all_chunks.extend(chunks)
                
                self.stats['processed'] += 1
                self.stats['chunks_created'] += len(chunks)
                
                if self.stats['processed'] % 10 == 0:
                    logger.info(f"Processed {self.stats['processed']}/{len(urls)} URLs, "
                              f"created {self.stats['chunks_created']} chunks")
                
            except Exception as e:
                logger.error(f"Error processing {url}: {e}")
                self.stats['failed'] += 1
        
        logger.info(f"Successfully processed {successful_fetches} URLs, created {len(all_chunks)} chunks")
        
        if all_chunks:
            batch_size = 50  
            
            for i in range(0, len(all_chunks), batch_size):
                batch_chunks = all_chunks[i:i + batch_size]
                texts = [chunk.content for chunk in batch_chunks]
                
                logger.info(f"Generating embeddings for chunk batch {i//batch_size + 1}/{(len(all_chunks) + batch_size - 1)//batch_size}")
                embeddings = self.generate_embeddings_batch(texts)
                
                if self.weaviate.add_chunks(batch_chunks, embeddings):
                    self.stats['chunks_stored'] += len(batch_chunks)
                    logger.info(f"Stored {len(batch_chunks)} chunks in Weaviate")
                else:
                    logger.error(f"Failed to store chunk batch {i//batch_size + 1}")
        
        elapsed_time = time.time() - self.stats['start_time']
        logger.info(f"""
Processing Complete!
==================
URLs processed: {self.stats['processed']}/{len(urls)}
Failed: {self.stats['failed']}
Chunks created: {self.stats['chunks_created']}
Chunks stored: {self.stats['chunks_stored']}
Time elapsed: {elapsed_time:.2f} seconds
Average time per URL: {elapsed_time/max(1, self.stats['processed']):.2f} seconds
        """)
        
        weaviate_stats = self.weaviate.get_stats()
        logger.info(f"Weaviate stats: {weaviate_stats}")
        self.weaviate.close()
    
    def run(self, urls: List[str]):
        asyncio.run(self.process_urls(urls))


if __name__ == "__main__":
    
    urls_file = "links.json" 
    if Path(urls_file).exists():
        with open(urls_file, "r") as f:
            urls = json.load(f)
        logger.info(f"Loaded {len(urls)} URLs from {urls_file}")
    else:
        urls=[]
        logger.warning(f"No urls found. Please provide your URL list in {urls_file}")
        
    pipeline = EmbeddingPipeline(
        weaviate_host="localhost",
        weaviate_port=8080,
        max_concurrent=5
    )

    pipeline.run(urls)
