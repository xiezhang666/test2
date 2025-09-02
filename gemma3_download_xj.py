# pip install accelerate

from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from PIL import Image
import requests
import torch


# jxie
# git clone https://huggingface.co/google/gemma-3-4b-it-qat-int4-unquantized
# conda activate zzh_baseline

# model_id = "google/gemma-3-12b-it"


model_id = "google/gemma-3-4b-it"
local_directory = "./gemma-3-4b-it"

# processor = AutoProcessor.from_pretrained(model_id)
# model = Gemma3ForConditionalGeneration.from_pretrained(
#     local_directory, device_map="auto"
# ).eval()

model = Gemma3ForConditionalGeneration.from_pretrained(
    model_id, device_map="cuda:0"
).eval()

processor = AutoProcessor.from_pretrained(model_id)

image_path = "/mnt/public/xuezy/test_gemma/happy.png"


prompt_text = "分析图中人物表情, 其表情为neutral, angry, happy, sad, worried, surprise之一"

# 分析判断图中人物表情,表情为neutral, angry, happy, sad, worried, surprise之一

messages = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "You are a helpful assistant."}]
    },
    {
        "role": "user",
        "content": [
            # {"type": "image", "image": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg"},
            {"type": "image", "image": image_path },
            {"type": "text", "text": prompt_text}        ]
    }
]

inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt"
).to(model.device, dtype=torch.bfloat16)

input_len = inputs["input_ids"].shape[-1]

with torch.inference_mode():
    generation = model.generate(**inputs, max_new_tokens=100, do_sample=False)
    generation = generation[0][input_len:]

decoded = processor.decode(generation, skip_special_tokens=True)
print(decoded)

# **Overall Impression:** The image is a close-up shot of a vibrant garden scene, 
# focusing on a cluster of pink cosmos flowers and a busy bumblebee. 
# It has a slightly soft, natural feel, likely captured in daylight.
