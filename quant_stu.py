import onnxruntime
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType
from onnxruntime.quantization import CalibrationMethod
from transformers import AutoTokenizer
import numpy as np
import os

# ================= TODO 4: 实现校准数据读取器 =================
class SmartCalibrationDataReader(CalibrationDataReader):
    def __init__(self, tokenizer, model_path):
        self.tokenizer = tokenizer
        # 自动获取模型输入名 (防止 input name mismatch)
        session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_names = [inp.name for inp in session.get_inputs()]

        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 校准数据太少会导致 INT8 质量显著劣化
        base = [
            "你好，介绍一下你自己。",
            "请用一句话解释什么是机器学习。",
            "人工智能有哪些应用场景？",
            "用通俗的话解释 Transformer。",
            "解释一下什么是注意力机制，并给出一个简单例子。",
            "Explain what an attention mechanism is.",
            "Summarize the main idea of gradient descent.",
            "What is the difference between classification and regression?",
            "写一段 Python 代码实现快速排序，并解释每步做什么。",
            "用中文解释什么是 ONNX Runtime。",
            "量化为什么能加速推理？",
            "写一封请假邮件，语气正式。",
            "请给出二分查找的时间复杂度并说明原因。",
            "Give a short example of a SQL query.",
            "将下面这句话翻译成英文：今天学习很充实。",
            "将下面这句话翻译成中文：Large language models can be deployed on edge devices.",
            "给我一个番茄炒蛋的步骤。",
            "请输出一个 Markdown 表格：对比 FP32/FP16/INT8 的优缺点。",
        ]
        topics_cn = ["计算机网络", "操作系统", "数据库", "编译原理", "线性代数", "概率论", "深度学习", "自然语言处理", "边缘计算", "分布式系统"]
        topics_en = ["computer vision", "reinforcement learning", "distributed systems", "MLOps", "model quantization", "ONNX Runtime", "systems performance"]
        extra: list[str] = []
        for t in topics_cn:
            extra.append(f"用 3 句话介绍{t}。")
            extra.append(f"请给出{t}的一个常见面试题并回答。")
            extra.append(f"请用要点列出学习{t}的路线图。")
            extra.append(f"{t}有哪些应用场景？")
        for t in topics_en:
            extra.append(f"In one paragraph, explain {t}.")
            extra.append(f"List 5 key points about {t}.")

        texts = base + extra

        self.data = iter(texts)

    def get_next(self):
        text = next(self.data, None)
        if text is None: return None
        
        # [YOUR CODE HERE] 
        # 1. 使用 tokenizer 处理 text，return_tensors="np"
        # 2. 将数据转换为 int64 类型
        # 3. 返回一个字典，键名必须与 self.input_names 匹配
        #    (提示：检查 input_ids 和 attention_mask 是否都在 input_names 里)
        inputs = self.tokenizer(
            text,
            return_tensors="np",
            padding="max_length",
            truncation=True,
            max_length=512,
        )

        next_t = {}
        if "input_ids" in self.input_names and "input_ids" in inputs:
            next_t["input_ids"] = inputs["input_ids"].astype(np.int64)
        if "attention_mask" in self.input_names and "attention_mask" in inputs:
            next_t["attention_mask"] = inputs["attention_mask"].astype(np.int64)

        if not next_t and len(self.input_names) == 1:
            name = self.input_names[0]
            if name in inputs:
                next_t[name] = inputs[name].astype(np.int64)

        return next_t

# 主程序
model_fp32 = "qwen3_fp32.onnx"
model_int8 = "qwen3_int8.onnx"

if not os.path.exists(model_fp32):
    print("未找到 FP32 模型，请先完成任务一。")
    exit(1)

tokenizer = AutoTokenizer.from_pretrained("./Qwen3-1.7B", trust_remote_code=True)
dr = SmartCalibrationDataReader(tokenizer, model_fp32)

print("--- Starting Quantization ---")

# ================= TODO 5: 执行静态量化 =================
# 提示：由于模型大于 2GB，直接量化会报错 Protobuf parsing failed。
# 你需要设置哪个参数来启用外部数据存储？
quantize_static(
    model_input=model_fp32,
    model_output=model_int8,
    calibration_data_reader=dr,
    # QDQ 在某些大模型上可能无法充分融合，导致每次推理都反量化权重，反而变慢
    quant_format=onnxruntime.quantization.QuantFormat.QOperator,
    # 采取更保守的策略：仅量化 (MatMul/Gemm) 且优先量化常量权重矩阵
    op_types_to_quantize=["MatMul", "Gemm"],
    per_channel=True,
    reduce_range=True,

    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    
    # [YOUR CODE HERE] 填入解决大模型存储限制的关键参数
    use_external_data_format=True,

    extra_options={
        # 仅量化 MatMul 的常量 B（权重）侧，显著提升稳定性
        "MatMulConstBOnly": True,
        "ActivationSymmetric": False,
        "WeightSymmetric": True,
    },
)

print(f"✅ Quantization Complete!")