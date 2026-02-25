import os
from vision_work import VisualWorkerAgent
from kg_engine import KGEngine

class ToolAnalyzer:
    def __init__(self):
        print("[System] Initializing VLM and KG Engine for Tool Analysis...")
        self.vlm = VisualWorkerAgent()
        self.kg = KGEngine()

    def build_vlm_enhanced_query(self, scene_facts: dict) -> str:
        """把 VLM 输出变成“短而有效”的检索增强串"""
        action = (scene_facts.get("Action") or "").strip()
        tool = (scene_facts.get("Tool") or "").strip()
        env = (scene_facts.get("Environment") or "").strip()

        parts = []
        if action and action.lower() != "unknown":
            parts.append(action)
        if tool and tool.lower() not in ("unknown", "none"):
            parts.append(tool)
        if env and env.lower() != "unknown":
            parts.append(env)

        return " ".join(parts).strip()

    def analyze_required_tool(self, image_path: str, user_query: str) -> dict:
        """
        核心功能：输入图像和语音需求，返回推荐的工具字典。
        """
        if not image_path or not os.path.exists(image_path):
            print(f"[Warning] Image not found: {image_path}. Fallback to text only.")
            scene_facts = {}
            vlm_hint = ""
        else:
            # 1) VLM：从图像抽取 Action/Tool/Environment
            scene_facts = self.vlm.extract_scene_facts(image_path)
            # 2) 拼接增强检索串
            vlm_hint = self.build_vlm_enhanced_query(scene_facts)
            
        print(f"  -> [VLM Facts]: {scene_facts}")
        print(f"  -> [Merged Hint]: {vlm_hint}")

        # 3) KG 检索
        result = self.kg.search_tool(user_query, vlm_hint, top_k=1)
        
        return result if result else {"name": "Unknown", "match_reason": "No match found"}