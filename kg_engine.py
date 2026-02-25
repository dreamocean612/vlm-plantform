import os
import csv
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# 默认从当前模块所在目录读取 TSV，避免受运行时 cwd 影响
KG_FILENAME = Path(__file__).resolve().parent / "tool_knowledge_graph.tsv"

class KGEngine:
    def __init__(self, tsv_path=KG_FILENAME):
        candidate_path = Path(tsv_path)
        if not candidate_path.is_absolute():
            candidate_path = Path(__file__).resolve().parent / candidate_path
        self.tsv_path = str(candidate_path.resolve())
        self.kg_data = {}
        self.collection = None
        self.embedder = None
        
        # 初始化
        self._init_vector_db()

    def _init_vector_db(self):
        print(f"[KG] 正在初始化向量数据库 (来源: {self.tsv_path})...")
        
        # 1. 初始化 ChromaDB (内存模式)
        chroma_client = chromadb.Client()
        try:
            chroma_client.delete_collection(name="factory_tools")
        except:
            pass
        
        # 注意：这里我们不指定 embedding_function，稍后手动传入向量
        self.collection = chroma_client.create_collection(name="factory_tools")
        
        # 2. 加载 Embedding 模型
        # 这里的模型加载如果之前成功了，现在应该也没问题
        print("[KG] 正在加载 Embedding 模型...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # 3. 读取 TSV
        if not os.path.exists(self.tsv_path):
            print(f"❌ 错误: 找不到文件 {self.tsv_path} (cwd={os.getcwd()})")
            return

        documents = []
        metadatas = []
        ids = []

        with open(self.tsv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            for i, row in enumerate(reader):
                if len(row) < 3: continue
                
                subject, predicate, obj = row[0].strip(), row[1].strip(), row[2].strip()
                
                if subject not in self.kg_data:
                    self.kg_data[subject] = {"LocatedIn": set(), "UsedFor": set()}
                
                if predicate == "LocatedIn":
                    self.kg_data[subject]["LocatedIn"].add(obj)
                elif predicate == "UsedFor":
                    self.kg_data[subject]["UsedFor"].add(obj)
                
                semantic_desc = f"{subject} is {predicate} {obj}"
                
                documents.append(semantic_desc)
                metadatas.append({"tool": subject, "type": predicate, "val": obj})
                ids.append(f"id_{i}")

        # 4. 关键修改：手动计算 Embedding，避免 ChromaDB 内部联网
        if documents:
            print(f"[KG] 正在本地计算 {len(documents)} 条数据的向量 (这可能需要几秒钟)...")
            # 批量计算向量
            embeddings = self.embedder.encode(documents).tolist()
            
            print(f"[KG] 正在存入数据库...")
            self.collection.add(
                documents=documents,
                embeddings=embeddings, # <--- 显式传入向量
                metadatas=metadatas,
                ids=ids
            )
            print("[KG] ✅ 知识图谱构建完成。")
        else:
            print("[KG] ⚠️ 警告: TSV 文件似乎是空的。")

    def search_tool(self, user_query, vlm_enhanced_query=None, top_k=3):
        """
        混合检索：结合 原始输入 + VLM增强词
        """
        # 如果 VLM 生成了内容，且和原句不一样，就拼起来增强
        # 例如: User="cut metal", VLM="Angle Grinder" -> Final="cut metal Angle Grinder"
        if vlm_enhanced_query and vlm_enhanced_query != user_query:
            final_query = f"{user_query} {vlm_enhanced_query}"
        else:
            final_query = user_query
            
        print(f"[KG] 🔍 最终检索词: '{final_query}'")
        
        query_vec = self.embedder.encode([final_query]).tolist()
        
        # ... (剩下的代码不变，执行查询) ...
        results = self.collection.query(
            query_embeddings=query_vec,
            n_results=top_k
        )
        # ...
        
        if not results['metadatas'] or not results['metadatas'][0]:
            return None

        found_tools = [m['tool'] for m in results['metadatas'][0]]
        best_tool = max(set(found_tools), key=found_tools.count)
        
        tool_info = self.kg_data.get(best_tool, {})
        location = list(tool_info.get("LocatedIn", ["未知位置"]))
        usage = list(tool_info.get("UsedFor", []))
        
        # 处理可能的空结果
        match_reason = "语义匹配"
        if results['documents'] and results['documents'][0]:
            match_reason = results['documents'][0][0]

        return {
            "name": best_tool,
            "location": location,
            "usage": usage,
            "match_reason": match_reason
        }
