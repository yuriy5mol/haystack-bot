import os
from loguru import logger
from dotenv import load_dotenv

from haystack import Document
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever

# Загружаем окружение
load_dotenv()

class MemoryManager:
    """Обертка над PineconeDocumentStore для управления долгосрочной памятью."""
    def __init__(self):
        # Используем индекс, указанный в .env (по умолчанию 'rag-bot-memory')
        self.index_name = os.getenv("PINECONE_INDEX", "rag-bot-memory")
        # Для OpenAI 'text-embedding-3-small' размерность равна 1536
        self.dimension = 1536
        
        logger.info(f"Подключение к индексу Pinecone: {self.index_name} (размерность {self.dimension})")

        self.document_store = PineconeDocumentStore(
            index=self.index_name,
            metric="cosine",
            dimension=self.dimension
        )
        
        # Используем встроенные компоненты Haystack для OpenAI
        self.doc_embedder = OpenAIDocumentEmbedder(model="text-embedding-3-small")
        self.text_embedder = OpenAITextEmbedder(model="text-embedding-3-small")
        
        self.retriever = PineconeEmbeddingRetriever(document_store=self.document_store)

    def save_message(self, user_id: str, content: str, role: str = "user"):
        """Сохраняет сообщение в Pinecone с нужными метаданными."""
        logger.debug(f"save_message: сохранение сообщения от [{role}] (длина: {len(content)} симв.) для user_id={user_id}")
        doc = Document(content=content, meta={"user_id": user_id, "role": role})
        # Прогоняем документ через встроенный эмбеддер OpenAI
        embedded_docs = self.doc_embedder.run(documents=[doc])["documents"]
        self.document_store.write_documents(embedded_docs)
        logger.info(f"Сообщение от [{role}] сохранено в память для пользователя {user_id}")

    def get_context(self, user_id: str, query: str, top_k: int = 5) -> str:
        """Извлекает исторический контекст, семантически близкий к текущему запросу."""
        logger.debug(f"get_context: запрос контекста для user_id={user_id}, query='{query}', top_k={top_k}")
        # 1. Делаем эмбеддинг запроса через встроенный эмбеддер OpenAI
        q_emb = self.text_embedder.run(text=query)["embedding"]
        
        # 2. Ищем в Pinecone с фильтром по user_id
        filters = {"field": "meta.user_id", "operator": "==", "value": user_id}
        
        results = self.retriever.run(query_embedding=q_emb, filters=filters, top_k=top_k)
        docs = results.get("documents", [])
        
        if not docs:
            logger.info(f"get_context: База пуста или ничего не найдено для user_id={user_id}")
            return ""
            
        logger.info(f"get_context: Извлечено {len(docs)} старых сообщений как контекст для user_id={user_id}")
        context_lines = []
        for d in docs:
            role = d.meta.get("role", "unknown")
            text = d.content
            logger.debug(f"  -> найдено в памяти: [{role}] {text[:50]}...")
            context_lines.append(f"[{role}]: {text}")
            
        return "\n".join(context_lines)
