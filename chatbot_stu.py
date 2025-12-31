import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer
import os

model_path = "qwen3_int8.onnx"
tokenizer_path = "./Qwen3-1.7B"

# 选择用GPU还是CPU推理
available = ort.get_available_providers()
use_gpu = 0
if use_gpu and "CUDAExecutionProvider" in available:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
else:
    providers = ["CPUExecutionProvider"]

sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

print(f">>> [ONNXRuntime] providers={providers}")

sess = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
model_input_names = [inp.name for inp in sess.get_inputs()]
model_output_names = [out.name for out in sess.get_outputs()]

fixed_seq_len = 512

tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# ================= TODO 6: 实现自回归生成循环 =================
def generate(prompt, max_tokens=500):
    # 量化后 logits 会更“尖锐/噪声更大”，纯 argmax 很容易陷入复读。
    temperature = 0.8
    top_p = 0.9
    top_k = 100
    repetition_penalty = 1.1

    def softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x)

    def sample_top_k_top_p(logits: np.ndarray, k: int, p: float) -> int:
        vocab = logits.shape[0]
        if k is None or k <= 0 or k >= vocab:
            k = vocab
        topk_idx = np.argpartition(logits, -k)[-k:]
        topk_logits = logits[topk_idx]
        probs = softmax(topk_logits)

        # 在 top-k 集合里再做 top-p
        if p is not None and p < 1.0:
            order = np.argsort(probs)[::-1]
            sorted_probs = probs[order]
            cum = np.cumsum(sorted_probs)
            cutoff = int(np.searchsorted(cum, p, side="left"))
            cutoff = max(0, min(cutoff, len(sorted_probs) - 1))
            keep_order = order[: cutoff + 1]
            keep_probs = probs[keep_order]
            keep_probs = keep_probs / np.sum(keep_probs)
            pick = int(np.random.choice(keep_order, p=keep_probs))
            return int(topk_idx[pick])

        return int(np.random.choice(topk_idx, p=probs))
    
    # 1. 预处理 Prompt
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(
        text,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=fixed_seq_len,
    )
    input_ids = inputs["input_ids"].astype(np.int64)
    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.astype(np.int64)
    if attention_mask is None:
        attention_mask = (input_ids != tokenizer.pad_token_id).astype(np.int64)

    # 当前有效 token 长度（batch=1）
    cur_len = int(attention_mask[0].sum())
    if cur_len <= 0:
        cur_len = 1
    
    print(f"Qwen: ", end="", flush=True)
    
    for _ in range(max_tokens):
        # [YOUR CODE HERE]
        # 1. 构造推理输入字典 ort_inputs
        if attention_mask is None:
            attention_mask = np.ones_like(input_ids, dtype=np.int64)

        ort_inputs = {}
        for name in model_input_names:
            if "input_ids" in name:
                ort_inputs[name] = input_ids.astype(np.int64)
            elif "attention_mask" in name:
                ort_inputs[name] = attention_mask.astype(np.int64)
        
        # 2. 执行推理 sess.run
        outputs = sess.run(None, ort_inputs)
        
        # 3. 获取下一个 token 的 ID (提示：取 logits 的最后一个位置，做 argmax)
        logits = outputs[0]
        pos = max(cur_len - 1, 0)
        next_logits = logits[0, pos, :].astype(np.float32)

        # repetition penalty：惩罚已出现过的 token，减少复读
        seen_tokens = set(int(t) for t in input_ids[0, :cur_len].tolist())
        if repetition_penalty and repetition_penalty != 1.0:
            for t in seen_tokens:
                v = next_logits[t]
                next_logits[t] = v / repetition_penalty if v > 0 else v * repetition_penalty

        # temperature
        if temperature and temperature != 1.0:
            next_logits = next_logits / float(temperature)

        next_token = sample_top_k_top_p(next_logits, top_k, top_p)
        
        # 4. 结束条件判断 (EOS token)
        if next_token == tokenizer.eos_token_id:
            break
        
        # 5. 打印当前生成的字
        word = tokenizer.decode([next_token], skip_special_tokens=True)
        print(word, end="", flush=True)
        
        # 6. 更新 input_ids (将新 token 拼接到末尾)
        if fixed_seq_len is not None:
            # 固定长度：先在 pad 区域“填充”新 token；满了之后再滑动窗口
            if cur_len < fixed_seq_len:
                input_ids[0, cur_len] = next_token
                attention_mask[0, cur_len] = 1
                cur_len += 1
            else:
                input_ids = np.concatenate(
                    [input_ids[:, 1:], np.array([[next_token]], dtype=np.int64)],
                    axis=1,
                )
                attention_mask = np.ones_like(input_ids, dtype=np.int64)
                cur_len = fixed_seq_len
        else:
            input_ids = np.concatenate([input_ids, np.array([[next_token]], dtype=np.int64)], axis=1)
            attention_mask = np.concatenate(
                [attention_mask, np.ones((attention_mask.shape[0], 1), dtype=np.int64)],
                axis=1,
            )
            cur_len += 1
        
    print("\n")

while True:
    q = input("\nUser: ")
    if q == "exit": break
    generate(q)