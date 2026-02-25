# 文件名: robot_allocator.py
import torch
import json
import re
from model_loader import ModelLoader

class RobotAllocator:
    def __init__(self):
        loader = ModelLoader()
        self.model, self.processor, self.device = loader.get_components()
        
        # 模拟 RAG 检索到的机器人能力知识库
        self.robot_knowledge_base = """
        Available Robots Knowledge Base:
        - 'robot_dog': A quadruped robot. Highly mobile. Specialized ONLY in 'move_to' actions.
        - 'humanoid': A bipedal robot with hands. Specialized ONLY in 'pick_up' and manipulation actions.
        - 'robot_arm': A stationary robotic arm. Specialized ONLY in 'detect_defect' actions.
        """

    def allocate(self, parsed_action_data):
        """
        根据解析出的动作，分配最合适的机器人。
        :param parsed_action_data: dict, 例如 {"action": "pick_up", "params": ["apple"]}
        """
        action = parsed_action_data.get("action", "unknown")
        params = parsed_action_data.get("params", [])
        
        if action == "error":
            return {"robot_name": "none", "action": "error", "params": []}

        deterministic_map = {
            "move_to": "robot_dog",
            "pick_up": "humanoid",
            "detect_defect": "robot_arm",
        }
        if action in deterministic_map:
            return {
                "robot_name": deterministic_map[action],
                "action": action,
                "params": params,
            }

        full_prompt = f"""{self.robot_knowledge_base}
        
        Task: We need to execute the action '{action}' with parameters {params}.
        Based on the knowledge base, which robot is the best fit to execute this action?
        
        You must respond STRICTLY in JSON format with no additional text.
        Format: {{"robot_name": "selected_robot_name"}}
        """
        
        messages = [{"role": "user", "content": [{"type": "text", "text": full_prompt}]}]
        prompt_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt_text, images=None, return_tensors="pt").to(self.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1]
        output_text = self.processor.batch_decode(generated_ids[:, input_len:], skip_special_tokens=True)[0].strip()
        
        # 解析 JSON 并组合最终给环境的指令格式
        try:
            match = re.search(r'\{.*\}', output_text, re.DOTALL)
            json_str = match.group(0) if match else output_text
            robot_data = json.loads(json_str)
            
            # 返回可以直接输入到 robot_env.execute_command 的完整字典
            return {
                "robot_name": robot_data.get("robot_name", "unknown"),
                "action": action,
                "params": params
            }
        except json.JSONDecodeError:
            print(f"[Warning] Allocator failed to parse JSON. Raw output: {output_text}")
            return {"robot_name": "unknown", "action": action, "params": params}
