import os
import tempfile
from typing import List, Optional, Tuple
from fastapi import UploadFile
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging
from app.services.qdrant_service import qdrant_service

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(self):
        pass

    async def save_upload_file_tmp(self, upload_file: UploadFile) -> str:
        """Save an uploaded file to a temporary file and return the path."""
        try:
            suffix = os.path.splitext(upload_file.filename)[1]
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            with open(tmp.name, 'wb') as f:
                content = await upload_file.read()
                f.write(content)
            return tmp.name
        except Exception as e:
            logger.error(f"Error saving temp file: {e}")
            raise

    def load_document(self, file_path: str, filename: str) -> List[Document]:
        """Load a document based on its extension."""
        ext = os.path.splitext(filename)[1].lower()
        if ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif ext in ['.txt', '.md']:
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        docs = loader.load()
        for doc in docs:
            doc.metadata['source'] = filename
        return docs

    def chunk_parent_child(
        self,
        documents: List[Document],
        parent_chunk_size: int = 1500,
        parent_chunk_overlap: int = 200,
        child_chunk_size: int = 350,
        child_chunk_overlap: int = 50,
    ) -> List[Document]:
        """
        Parent-Child chunking strategy:

        1. Split documents into large "parent" chunks.
        2. For each parent chunk, split into smaller "child" chunks.
        3. Each child document stores its own text (for embedding) but also
           carries the full parent text inside its metadata (for retrieval).

        At query time, the vector store finds the best-matching children,
        but the LLM receives the richer parent context instead of the
        small child snippet. This gives precise retrieval + rich context.
        """
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        child_docs: List[Document] = []

        parent_chunks = parent_splitter.split_documents(documents)
        logger.info(f"Generated {len(parent_chunks)} parent chunks.")

        for parent_idx, parent_doc in enumerate(parent_chunks):
            parent_text = parent_doc.page_content
            children = child_splitter.split_documents([parent_doc])

            for child_idx, child_doc in enumerate(children):
                # Attach parent context into metadata
                child_doc.metadata['parent_text'] = parent_text
                child_doc.metadata['parent_idx'] = parent_idx
                child_doc.metadata['child_idx'] = child_idx
                child_docs.append(child_doc)

        logger.info(f"Generated {len(child_docs)} child chunks from {len(parent_chunks)} parents.")
        return child_docs

    async def process_and_index_files(
        self,
        files: List[UploadFile],
        collection_name: str,
        chunking_strategy: str,
        embedding_method: Optional[str] = None
    ) -> int:
        """Process multiple files, chunk them (parent-child), and index in Qdrant."""

        all_docs = []
        tmp_files = []

        try:
            # 1. Load all files
            for file in files:
                tmp_path = await self.save_upload_file_tmp(file)
                tmp_files.append(tmp_path)
                docs = self.load_document(tmp_path, file.filename)
                all_docs.extend(docs)

            # 2. Chunk documents — only parent-child supported
            if chunking_strategy == 'parent-child':
                chunks = self.chunk_parent_child(all_docs)
            else:
                # Fallback: treat any other value as parent-child
                logger.warning(f"Unknown strategy '{chunking_strategy}', using parent-child.")
                chunks = self.chunk_parent_child(all_docs)

            logger.info(f"Total chunks to index: {len(chunks)}")

            if not chunks:
                return 0

            # 3. Determine embedding model name
            model_key = embedding_method or 'bge'

            # 4. Create collection with the right vector dimension
            sample_embedding = qdrant_service.get_embedding("test", model_key)
            vector_size = len(sample_embedding)
            qdrant_service.create_collection_if_not_exists(collection_name, vector_size)

            # 5. Upsert child chunks (each carrying its parent context)
            qdrant_service.upsert_documents(collection_name, chunks, model_key)

            return len(chunks)

        finally:
            for tmp_path in tmp_files:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)


document_service = DocumentService()
