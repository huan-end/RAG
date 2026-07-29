import json
import os
import sqlite3
from pathlib import Path
from typing import Any
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from RAG import RAGRetriever


load_dotenv()

VECTOR_STORE_DIR = "VectorStore"
CHAT_DB = "chat_history.db"
THREAD_ID = "user001"
SYSTEM_PROMPT_FILE = "agent_prompt.txt"

COLLECTION_CONFIGS = {
    "collection_a": {
        "file_path": "Chunks/money_chunks.jsonl",
        "name": "奖学金与资助知识库"
    },
    "collection_b": {
        "file_path": "Chunks/mtd_chunks.jsonl",
        "name": "移动目标防御知识库"
    },
    "collection_c": {
        "file_path": "Chunks/novel_chunks.jsonl",
        "name": "小说知识库"
    }
}

model = init_chat_model(
    model="deepseek-v4-flash",
    temperature=0,
    api_key=os.getenv("DEEP_API_KEY"),
    base_url=os.getenv("DEEP_BASE_URL")
)

retriever = RAGRetriever(persist_directory=VECTOR_STORE_DIR)

for collection_name, config in COLLECTION_CONFIGS.items():
    collection = retriever.get_collection(collection_name)
    if collection.count() == 0:
        retriever.build_collection_from_jsonl(
            collection_name=collection_name,
            file_path=config["file_path"]
        )

def normalize_result(result: Any) -> dict[str, Any]:
    """统一不同格式的知识库检索结果。"""
    if isinstance(result, dict):
        return {
            "content": result.get("content")
                       or result.get("document")
                       or result.get("text")
                       or result.get("page_content")
                       or "",
            "score": result.get("score")
                     if result.get("score") is not None
                     else result.get("rerank_score", result.get("similarity")),
            "metadata": result.get("metadata", {})
        }

    if isinstance(result, (list, tuple)) and len(result) >= 2:
        document, score = result[0], result[1]

        if isinstance(document, str):
            return {"content": document, "score": score, "metadata": {}}

        return {
            "content": getattr(document, "page_content", str(document)),
            "score": score,
            "metadata": getattr(document, "metadata", {})
        }

    return {"content": str(result), "score": None, "metadata": {}}


@tool
def knowledge_search(query: str, collection_name: str) -> str:
    """
    检索指定知识库。
    参数：
    query：适合向量检索的完整问题。
    collection_name：知识库名称，只能是collection_a、collection_b或collection_c。
    """
    if collection_name not in COLLECTION_CONFIGS:
        return json.dumps({
            "status": "invalid_collection",
            "message": f"不存在知识库：{collection_name}",
            "available_collections": list(COLLECTION_CONFIGS)
        }, ensure_ascii=False)

    try:
        results = retriever.search(
            collection_name=collection_name,
            query=query,
            retrieve_k=5,
            rerank_k=3
        )

        if not results:
            return json.dumps({
                "status": "not_found",
                "collection_name": collection_name,
                "collection_title": COLLECTION_CONFIGS[collection_name]["name"],
                "query": query,
                "message": "对应知识库中没有找到相关资料。"
            }, ensure_ascii=False)

        return json.dumps({
            "status": "success",
            "collection_name": collection_name,
            "collection_title": COLLECTION_CONFIGS[collection_name]["name"],
            "query": query,
            "results": [normalize_result(result) for result in results]
        }, ensure_ascii=False)

    except Exception as e:
        raise RuntimeError(f"知识库检索失败：{e}") from e


@tool
def web_search(query: str) -> str:
    """
    搜索互联网信息。
    用于最新论文、新闻、实时数据、当前政策及知识库之外的信息。
    """
    api_key = os.getenv("SEARCH_API_KEY")

    if not api_key:
        return json.dumps({
            "status": "error",
            "message": "未配置SEARCH_API_KEY。"
        }, ensure_ascii=False)

    try:
        response = requests.get(
            "https://www.searchapi.io/api/v1/search",
            params={
                "engine": "google",
                "q": query,
                "api_key": api_key
            },
            timeout=8
        )
        response.raise_for_status()

        results = [
            {
                "title": item.get("title", ""),
                "link": item.get("link", ""),
                "snippet": item.get("snippet", "")
            }
            for item in response.json().get("organic_results", [])[:3]
        ]

        return json.dumps({
            "status": "success",
            "query": query,
            "results": results
        }, ensure_ascii=False)

    except requests.RequestException as e:
        raise RuntimeError(f"网络搜索失败：{e}") from e

SYSTEM_PROMPT = Path(SYSTEM_PROMPT_FILE).read_text(encoding="utf-8")



def reset_chat_database(
    database_path: str = CHAT_DB,
) -> None:
    """程序启动时删除旧的对话历史数据库。"""
    path = Path(database_path)

    if path.exists():
        path.unlink()
        print(f"已清空旧对话历史：{path}")


reset_chat_database()

sqlite_connection = sqlite3.connect(CHAT_DB, check_same_thread=False)
checkpointer = SqliteSaver(sqlite_connection)

agent = create_agent(
    model=model,
    tools=[knowledge_search, web_search],
    system_prompt=SYSTEM_PROMPT,
    middleware=[ToolRetryMiddleware(max_retries=2, backoff_factor=2)],
    checkpointer=checkpointer
)


def extract_message_text(message: AIMessage) -> str:
    """提取AI消息文本。"""
    if isinstance(message.content, str):
        return message.content.strip()

    if isinstance(message.content, list):
        return "".join(
            item if isinstance(item, str) else item.get("text", "")
            for item in message.content
            if isinstance(item, (str, dict))
        ).strip()

    return str(message.content).strip()


def get_answer(result: dict[str, Any]) -> str:
    """提取Agent最后一条有效回答。"""
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage):
            answer = extract_message_text(message)
            if answer:
                return answer

    return "模型没有返回有效回答。"


def ask(question: str, thread_id: str = THREAD_ID) -> str:
    """向Agent提问。"""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id}}
    )
    return get_answer(result)


def main() -> None:
    print(f"会话ID：{THREAD_ID}\n输入exit退出")

    try:
        while True:
            question = input("\n用户：").strip()

            if not question:
                continue

            if question.lower() == "exit":
                break

            try:
                print(f"\n助手：{ask(question)}")
            except Exception as e:
                print(f"\n请求失败：{e}")
    finally:
        sqlite_connection.close()


if __name__ == "__main__":
    main()