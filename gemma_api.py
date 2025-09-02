import google.generativeai as genai
from PIL import Image
import os

# 配置你的 API Key
# 建议将 API Key 存储在环境变量中以确保安全
# os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY"
# 或者直接在代码中设置（不推荐用于生产环境）
genai.configure(api_key="AIzaSyA_botCsASIAUfRODEiFjKDRSpHFynDMKc")

# 加载图片
# 注意: Gemini API 接受 PIL Image 对象作为输入
image_path = "happy.png"
img = Image.open(image_path)

# 编写文本提示词
prompt_text = "分析图中人物表情给出neutral, angry, happy, sad, worried, surprise中的一个。只回复情绪数组中的一个。"

# 创建一个 ChatSession 对象
# Gemma 3 4B-it 是一个多模态模型，支持图片和文本的混合输入
print("开始创建模型")
model = genai.GenerativeModel('gemma-3-4b-it')

# 发送请求并获取响应
# 在内容列表中同时传入文本和图像
print("开始请求")
response = model.generate_content([prompt_text, img])

# 打印结果
# response.text 包含了模型生成的文本
print(response.text)