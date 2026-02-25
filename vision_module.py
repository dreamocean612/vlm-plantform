import torch
from transformers.image_utils import load_image
from model_loader import ModelLoader

class VisionCapability:
    def __init__(self):
        # 从 Loader 获取模型，而不是重新加载
        loader = ModelLoader()
        self.model, self.processor, self.device = loader.get_components()

    def analyze_image(self, image_source, prompt="Describe this image in detail.", max_new_tokens=64):
        """
        专门用于图片分析的功能
        :param image_source: 图片路径、URL或 PIL Image 对象
        :param prompt: 针对图片的具体问题
        """
        # 加载图片
        try:
            if isinstance(image_source, str):
                image = load_image(image_source)
            else:
                image = image_source
            if hasattr(image, "copy") and hasattr(image, "thumbnail"):
                image = image.copy()
                image.thumbnail((768, 768))
        except Exception as e:
            return f"Error loading image: {e}"

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }]
        
        # 构建输入 (完全使用 Qwen 推荐的 apply_chat_template 方式)
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        # 将输入移动到模型所在的设备上
        inputs = inputs.to(self.model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.model.dtype)
        if "pixel_values_videos" in inputs:
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(dtype=self.model.dtype)

        # 生成描述
        try:
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=False,
                )
        except torch.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return "Unknown"

        # 截断输入部分的 token，只保留模型生成的新 token
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        return output.strip()
