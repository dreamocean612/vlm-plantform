import os
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

class ModelLoader:
    _instance = None
    _model = None
    _processor = None
    _device = None

    def __new__(cls):
        """确保模型只加载一次 (Singleton Pattern)"""
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
            cls._load_model()
        return cls._instance

    @classmethod
    def _load_model(cls):
        print("[System] Initializing Qwen3-VL Core...")
        cls._device = "cuda" if torch.cuda.is_available() else "cpu"
        model_id = "Qwen/Qwen3-VL-2B-Instruct"
        if cls._device == "cuda":
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        model_dtype = torch.float16 if cls._device == "cuda" else torch.float32
        
        # 1. 加载处理器
        try:
            cls._processor = AutoProcessor.from_pretrained(
                model_id,
                max_pixels=512 * 28 * 28,
            )
        except TypeError:
            # 兼容不支持 max_pixels 参数的 transformers 版本
            cls._processor = AutoProcessor.from_pretrained(model_id)
        
        # 2. 加载模型
        # 使用 Qwen3VLForConditionalGeneration，并启用 device_map="auto" 自动分配显存
        cls._model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        
        cls._model.eval()
        print(f"[System] Model loaded on {cls._device} (device_map handled).")

    def get_components(self):
        """返回模型实例、处理器和设备信息"""
        return self._model, self._processor, self._device
