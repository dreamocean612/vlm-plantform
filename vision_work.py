# visual_worker_agent.py (你也可以直接放回原文件里)
import os
from vision_module import VisionCapability  # 你已有 

class VisualWorkerAgent:
    def __init__(self):
        self.eye = VisionCapability()

    def extract_scene_facts(self, image_path: str) -> dict:
        """Return structured scene facts: action/tool/environment."""
        if (not image_path) or (not os.path.exists(image_path)):
            return {"Action": "Unknown", "Tool": "Unknown", "Environment": "Unknown"}

        tasks = [
            ("Action",
             "Look at the image. What is the single main physical action the person is doing? "
             "Answer with ONE verb ending in -ing. Do not output a sentence."),
            ("Tool",
             "Look at the image. What is the main tool being held or used? "
             "Answer with the tool name only. If no tool is visible, say 'None'."),
            ("Environment",
             "Look at the image. Is this an Office, a Factory, a Construction Site, or Outdoors? "
             "Choose the best fit. Answer with ONE word.")
        ]

        out = {}
        for key, prompt in tasks:
            resp = self.eye.analyze_image(
                image_source=image_path,
                prompt=prompt,
                max_new_tokens=24,
            )  # 关键：每次带图问
            clean = resp.replace(".", "").strip()
            if len(clean) > 30:
                clean = clean.split("\n")[0]
            out[key] = clean

        # 防御：缺字段则补齐
        for k in ["Action", "Tool", "Environment"]:
            out.setdefault(k, "Unknown")
        return out
