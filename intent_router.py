import os
import torch
from transformers.image_utils import load_image
from model_loader import ModelLoader

class IntentRouter:
    def __init__(self, enable_vlm_fallback: bool = False):
        print("[System] Initializing Multimodal Intent Router Layer...")
        # 默认先走轻量规则，避免在 8GB 显存上因路由阶段触发 OOM
        self.enable_vlm_fallback = enable_vlm_fallback
        self.model = None
        self.processor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_model(self):
        if self.model is None or self.processor is None:
            loader = ModelLoader()
            self.model, self.processor, self.device = loader.get_components()

    @staticmethod
    def _keyword_route(instruction: str):
        text = str(instruction or "").lower()

        nav_keywords = (
            "guide me",
            "navigate",
            "take me to",
            "lead me to",
            "go to",
            "bring me to",
            "show me the way",
            "带我",
            "导航",
            "前往",
        )
        if any(keyword in text for keyword in nav_keywords):
            return "NAVIGATION"

        tool_keywords = (
            "检测", "检查", "缺陷", "瑕疵",
            "inspect", "defect", "quality check",
            "tool", "drill", "grinder", "weld", "cut", "fix",
            "torque", "machine", "blade",
        )
        if any(keyword in text for keyword in tool_keywords):
            return "TOOL"

        return None

    def route_intent(self, instruction: str, image_path: str = "") -> str:
        """
        结合用户的语音和当前视角的图片，综合判断意图。
        """
        rule_decision = self._keyword_route(instruction)
        if rule_decision:
            return rule_decision

        # 低显存模式：未命中规则时默认 TOOL，避免路由阶段引发 OOM
        if not self.enable_vlm_fallback:
            return "TOOL"

        self._ensure_model()

        prompt = (
            f"User instruction: '{instruction}'.\n"
            "Based on the user's instruction and the provided image, determine the core intent.\n"
            "- If the user explicitly asks to be guided, navigated, or wants the robot to move to a location (e.g., 'guide me', 'go to'), reply ONLY with: NAVIGATION\n"
            "- If the user is struggling with a physical task, needs a tool, or is describing a physical object's state (e.g., 'too hard', 'cutting', 'fix this'), reply ONLY with: TOOL\n"
            "Answer ONLY with 'NAVIGATION' or 'TOOL'."
        )
        
        content = []
        # 如果有图片，将图片加入 prompt
        if image_path and os.path.exists(image_path):
            try:
                image = load_image(image_path)
                if hasattr(image, "copy") and hasattr(image, "thumbnail"):
                    image = image.copy()
                    image.thumbnail((768, 768))
                content.append({"type": "image", "image": image})
            except Exception as e:
                print(f"[Router Warning] Could not load image: {e}")
                
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]
        
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt"
        ).to(self.device)
        if "pixel_values" in inputs and self.model is not None:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.model.dtype)
        if "pixel_values_videos" in inputs and self.model is not None:
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(dtype=self.model.dtype)

        # 禁用采样，让分类结果更稳定
        try:
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs, max_new_tokens=6, do_sample=False, use_cache=False
                )
        except torch.OutOfMemoryError:
            print("[Router Warning] CUDA OOM during intent routing; fallback to TOOL.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return "TOOL"

        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip().upper()
        
        if "NAVIGATION" in output:
            return "NAVIGATION"
        return "TOOL"
