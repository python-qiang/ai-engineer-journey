"""
tools/chroma_peek.py - 看看 Chroma 里实际存了什么: 每条记录的 id、原文、metadata、向量(维度 + 前几个数)

如果 `chroma run --path .cache/chroma` 的服务开着, 就通过 HTTP 读; 否则直接读本地文件。只读, 不修改任何数据。

用法:
    python tools/chroma_peek.py                         # 列出所有 collection
    python tools/chroma_peek.py sample_docs__qwen3-vl-embedding 3   # 看某个 collection 的前 3 条
"""

import sys
from pathlib import Path

import chromadb

DB_PATH = Path(__file__).resolve().parents[1] / ".cache" / "chroma"


def connect():
    try:
        client = chromadb.HttpClient(host="localhost", port=8000)
        client.heartbeat()
        print("(connected to the running server at http://localhost:8000)\n")
        return client
    except ValueError:  # chromadb raises ValueError when no server answers
        print(f"(no server running; reading files in {DB_PATH})\n")
        return chromadb.PersistentClient(path=str(DB_PATH))


def main():
    client = connect()
    if len(sys.argv) < 2:
        for col in client.list_collections():
            print(f"{col.name:<36} records={col.count():<4} metadata={col.metadata}")
        return
    col = client.get_collection(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    data = col.get(limit=limit, include=["documents", "metadatas", "embeddings"])
    print(f"collection {col.name}: {col.count()} records, config={col.configuration}\n")
    for i, record_id in enumerate(data["ids"]):
        vector = data["embeddings"][i]
        print(f"--- record {i + 1}: id = {record_id}")
        print(f"document  : {data['documents'][i]}")
        print(f"metadata  : {data['metadatas'][i]}")
        print(
            f"embedding : {len(vector)} dims, first 8 = {[round(float(x), 4) for x in vector[:8]]}\n"
        )


if __name__ == "__main__":
    main()
