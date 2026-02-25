import csv
import os
from typing import Dict, List

try:
    import chromadb
except Exception:
    chromadb = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


KB_FILENAME = "action_knowledge_base.tsv"
EMBED_MODEL_ID = "all-MiniLM-L6-v2"
COLLECTION_NAME = "action_knowledge"
DEFAULT_ACTIONS = [
    {
        "action": "move_to",
        "description": "Used for navigation, walking, guiding, or going to a specific location.",
        "params": "location_name",
        "keywords": "navigate guide go walk move location destination station point route",
    },
    {
        "action": "pick_up",
        "description": "Used for grabbing, holding, fetching, carrying, or taking an object/tool.",
        "params": "item_name",
        "keywords": "pick fetch grab hold carry tool object material bring",
    },
    {
        "action": "detect_defect",
        "description": "Used for defect inspection or quality checking on an object.",
        "params": "target_name",
        "keywords": "detect inspect check defect quality issue flaw crack scratch damage 检测 检查 缺陷 瑕疵 问题",
    },
]


class ActionRAGEngine:
    def __init__(self, kb_path: str = ""):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.kb_path = kb_path or os.path.join(base_dir, KB_FILENAME)
        self.action_data: Dict[str, Dict[str, str]] = {}
        self.collection = None
        self.embedder = None
        self._init_vector_db()

    def _init_vector_db(self):
        print(f"[ActionRAG] Initializing from {self.kb_path} ...")

        if not os.path.exists(self.kb_path):
            print(f"[ActionRAG] Warning: KB file not found: {self.kb_path}")
            return

        documents: List[str] = []
        metadatas: List[Dict[str, str]] = []
        ids: List[str] = []

        with open(self.kb_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for i, row in enumerate(reader):
                action = (row.get("action") or "").strip()
                description = (row.get("description") or "").strip()
                params = (row.get("params") or "").strip()
                keywords = (row.get("keywords") or "").strip()

                if not action:
                    continue

                self.action_data[action] = {
                    "action": action,
                    "description": description,
                    "params": params,
                    "keywords": keywords,
                }

                doc = (
                    f"Action: {action}. "
                    f"Description: {description}. "
                    f"Parameters: {params}. "
                    f"Keywords: {keywords}."
                )
                documents.append(doc)
                metadatas.append({"action": action})
                ids.append(f"action_{i}")

        if not documents:
            print("[ActionRAG] Warning: KB file is empty.")
            return

        if chromadb is None or SentenceTransformer is None:
            print("[ActionRAG] Warning: embedding dependencies missing. Using keyword fallback.")
            return

        chroma_client = chromadb.Client()
        try:
            chroma_client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass
        self.collection = chroma_client.create_collection(name=COLLECTION_NAME)

        self.embedder = SentenceTransformer(EMBED_MODEL_ID)
        embeddings = self.embedder.encode(documents).tolist()
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        print(f"[ActionRAG] Loaded {len(documents)} actions.")

    def retrieve_for_instruction(self, instruction: str, target_objects: str, top_k: int = 3) -> List[Dict[str, str]]:
        if not self.collection or not self.embedder:
            return self._keyword_retrieve(instruction, target_objects, top_k)

        query = f"Instruction: {instruction}\nTarget Objects: {target_objects}"
        query_embedding = self.embedder.encode([query]).tolist()
        n_results = max(1, min(top_k, len(self.action_data)))

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
        )

        if not results.get("metadatas") or not results["metadatas"][0]:
            return self.get_fallback_actions(top_k)

        retrieved = []
        seen = set()
        for meta in results["metadatas"][0]:
            action = (meta or {}).get("action", "")
            if not action or action in seen:
                continue
            seen.add(action)
            if action in self.action_data:
                retrieved.append(self.action_data[action])

        if retrieved:
            return retrieved

        return self._keyword_retrieve(instruction, target_objects, top_k)

    def get_fallback_actions(self, top_k: int = 3) -> List[Dict[str, str]]:
        actions = list(self.action_data.values()) or DEFAULT_ACTIONS
        return actions[: max(1, min(top_k, len(actions)))]

    def _keyword_retrieve(self, instruction: str, target_objects: str, top_k: int) -> List[Dict[str, str]]:
        query = f"{instruction} {target_objects}".lower()
        actions = list(self.action_data.values()) or DEFAULT_ACTIONS

        scored = []
        for item in actions:
            tokens = (item.get("keywords", "") + " " + item.get("description", "")).lower().split()
            score = sum(1 for token in tokens if token in query)
            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [item for score, item in scored if score > 0]
        if not selected:
            return self.get_fallback_actions(top_k)
        return selected[: max(1, min(top_k, len(selected)))]
