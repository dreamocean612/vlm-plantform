# 文件名: action_analyzer.py
import torch
import json
import re
import ast  # 新增：用于解析单引号的 Python 字典
from model_loader import ModelLoader
from action_rag_engine import ActionRAGEngine

class ActionAnalyzer:
    def __init__(self):
        # 从 Loader 获取同一个模型实例
        loader = ModelLoader()
        self.model, self.processor, self.device = loader.get_components()
        self.action_rag = ActionRAGEngine()

    @staticmethod
    def _format_retrieved_actions(retrieved_actions):
        lines = []
        candidates = []
        for i, item in enumerate(retrieved_actions, start=1):
            action = (item.get("action") or "unknown").strip()
            description = (item.get("description") or "").strip()
            params = (item.get("params") or "").strip()
            lines.append(f"{i}. '{action}': {description} Requires parameters: {params}.")
            candidates.append(action)
        return "\n".join(lines), candidates

    @staticmethod
    def _extract_primary_target(target_objects):
        if isinstance(target_objects, (list, tuple)) and target_objects:
            return str(target_objects[0]).strip() or "current_object"

        if isinstance(target_objects, str):
            target_text = target_objects.strip()
            if not target_text:
                return "current_object"
            try:
                parsed = ast.literal_eval(target_text)
                if isinstance(parsed, (list, tuple)) and parsed:
                    return str(parsed[0]).strip() or "current_object"
            except Exception:
                pass
            if target_text not in ("[]", "None", "none"):
                return target_text.strip("[]'\" ") or "current_object"

        return "current_object"

    @staticmethod
    def _is_defect_detection_instruction(instruction: str) -> bool:
        text = str(instruction or "").strip().lower()
        if not text:
            return False

        trigger_keywords = [
            "inspect",
            "defect",
            "check this",
            "check it",
            "quality check",
        ]
        return any(keyword in text for keyword in trigger_keywords)

    def analyze_intent(self, instruction, target_objects):
        """
        处理自然语言，理解意图并映射到标准动作。
        """
        if self._is_defect_detection_instruction(instruction):
            target_name = self._extract_primary_target(target_objects)
            if target_name.lower() in ("unknown", "unknown_tool", "none", "null", "[]"):
                target_name = "current_object"
            return {"action": "detect_defect", "params": [target_name]}

        retrieved_actions = self.action_rag.retrieve_for_instruction(
            instruction=instruction,
            target_objects=str(target_objects),
            top_k=3,
        )
        rag_context, candidate_actions = self._format_retrieved_actions(retrieved_actions)
        if not candidate_actions:
            candidate_actions = ["move_to", "pick_up", "detect_defect"]
            rag_context = (
                "1. 'move_to': Used for navigation. Requires parameters: location_name.\n"
                "2. 'pick_up': Used for fetching/holding objects. Requires parameters: item_name.\n"
                "3. 'detect_defect': Used for defect inspection. Requires parameters: target_name."
            )

        # 构造带有 RAG 检索结果的 Prompt
        full_prompt = f"""Retrieved Actions Knowledge Base (Embedding RAG):
        {rag_context}

        Candidate actions (must choose one): {candidate_actions}
        
        Task: Analyze the user's instruction and target objects, then select the best action from the knowledge base.
        
        --- Examples ---
        User Instruction: "Walk to the kitchen"
        Target Objects: ['kitchen']
        Response: {{"action": "move_to", "params": ["kitchen"]}}
        
        User Instruction: "Pick up the blue box"
        Target Objects: ['blue_box']
        Response: {{"action": "pick_up", "params": ["blue_box"]}}

        User Instruction: "Please inspect this part for defects"
        Target Objects: ['gear_1']
        Response: {{"action": "detect_defect", "params": ["gear_1"]}}
        ----------------
        
        Now, process the following:
        User Instruction: "{instruction}"
        Target Objects: {target_objects}
        
        You must respond STRICTLY in JSON format with no additional text. 
        The "action" value MUST be one of: {candidate_actions}
        Format: {{"action": "selected_action", "params": ["param1", "param2"]}}
        """
        
        messages = [{"role": "user", "content": [{"type": "text", "text": full_prompt}]}]
        prompt_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt_text, images=None, return_tensors="pt").to(self.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False, # 使用 Greedy decoding 保证稳定性
                temperature=None,
                use_cache=False,
            )

        input_len = inputs["input_ids"].shape[1]
        output_text = self.processor.batch_decode(generated_ids[:, input_len:], skip_special_tokens=True)[0].strip()
        
        # 【优化点2】：增强解析鲁棒性，兼容单引号
        try:
            match = re.search(r'\{.*\}', output_text, re.DOTALL)
            json_str = match.group(0) if match else output_text
            
            # 首先尝试标准的 json 解析
            try:
                parsed = json.loads(json_str)
            except json.JSONDecodeError:
                # 如果失败（比如因为单引号），尝试使用 ast.literal_eval 解析 Python 字典
                parsed = ast.literal_eval(json_str)

            if not isinstance(parsed, dict):
                raise ValueError("Parsed output is not a dict.")

            # 约束 action 在候选集合内，避免模型自由发挥导致后续执行失败
            action_value = str(parsed.get("action", "")).strip()
            candidate_map = {a.lower(): a for a in candidate_actions}
            normalized_action = candidate_map.get(action_value.lower())
            if normalized_action:
                parsed["action"] = normalized_action
            elif candidate_actions:
                print(f"[Warning] Unknown action '{action_value}'. Fallback to '{candidate_actions[0]}'.")
                parsed["action"] = candidate_actions[0]

            params = parsed.get("params", [])
            if not isinstance(params, list):
                parsed["params"] = [str(params)] if params else []

            return parsed
                
        except Exception as e:
            print(f"[Warning] Failed to parse output. Raw output: {output_text} | Error: {e}")
            return {"action": "error", "params": []}


# ==========================================
# 测试代码：你可以直接运行这个脚本来测试输入输出
# ==========================================
if __name__ == "__main__":
    print("正在加载模型并初始化 ActionAnalyzer...")
    analyzer = ActionAnalyzer()
    print("初始化完成！开始测试输入输出：\n")

    # 模拟你发给模型的数据
    test_cases = [
        {"instruction": "Please go to the first position.", "targets": "['position_1']"},
        {"instruction": "Grab the red apple for me.", "targets": "['red_apple']"},
        {"instruction": "Could you check this part for defects?", "targets": "['gear_1']"}
    ]

    for case in test_cases:
        instruction = case["instruction"]
        targets = case["targets"]
        
        print("-" * 40)
        print(f"📥 [输入] 自然语言指令: {instruction}")
        print(f"📥 [输入] 目标物体: {targets}")
        
        # 调用方法
        result = analyzer.analyze_intent(instruction, targets)
        
        print(f"📤 [输出] 解析出的动作字典: {result}")
        print(f"   -> 提取动作: {result.get('action')}")
        print(f"   -> 提取参数: {result.get('params')}")
