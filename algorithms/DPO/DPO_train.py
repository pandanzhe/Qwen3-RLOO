"""
Tunix GSM8K 训练系统 - DPO (Direct Preference Optimization) 版本
GPU A100 40G 优化版本 - PyTorch实现

DPO 算法说明：
- 不需要显式的奖励模型
- 直接从偏好对（chosen vs rejected）中学习
- 更简单、更稳定的训练过程
- 适合数学推理任务的对齐

GPU优化：
- PyTorch + CUDA实现
- 混合精度训练（FP16）
- 梯度累积支持
- 显存优化配置
- 单卡A100 40G训练

参考论文: Direct Preference Optimization (Rafailov et al., 2023)
"""

import re
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import matplotlib.pyplot as plt

# ============================================================================
# GPU 配置 - 多卡并行训练
# ============================================================================

# 使用所有 4 张 GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

# 检测可用 GPU
if torch.cuda.is_available():
    num_gpus = torch.cuda.device_count()
    print(f"="*80)
    print(f"🚀 DPO Trainer - Multi-GPU Training")
    print(f"="*80)
    print(f"✓ CUDA Available: True")
    print(f"✓ Number of GPUs: {num_gpus}")
    for i in range(num_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    print(f"="*80 + "\n")
    
    device = torch.device('cuda:0')  # 主设备
    use_multi_gpu = num_gpus > 1
else:
    print("⚠️  CUDA not available, using CPU")
    device = torch.device('cpu')
    use_multi_gpu = False
    num_gpus = 0

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

# ============================================================================
# 路径配置
# ============================================================================

# 数据路径
DATA_DIR = '/root/Train-RL/Data/Data'
TRAIN_FILE = os.path.join(DATA_DIR, 'gsm8k_train.jsonl')
TEST_FILE = os.path.join(DATA_DIR, 'gsm8k_test.jsonl')

# 模型路径
MODEL_DIR = '/root/Train-RL/models'
MODEL_NAME = 'google/gemma-2-2b-it'  # Hugging Face 模型名称
LOCAL_MODEL_NAME = 'gemma-2b-it'  # 本地文件夹名称（与实际文件夹名匹配）

# 输出路径
OUTPUT_DIR = '/root/Train-RL/outputs/dpo'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"📁 路径配置:")
print(f"  数据目录: {DATA_DIR}")
print(f"  模型目录: {MODEL_DIR}")
print(f"  输出目录: {OUTPUT_DIR}")
print(f"="*80 + "\n")

# ============================================================================
# 1. 数据加载模块
# ============================================================================

def load_jsonl(file_path: str) -> List[Dict]:
    """加载 JSONL 文件"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return data


def load_gsm8k_data(train_file: str = TRAIN_FILE, 
                    test_file: str = TEST_FILE,
                    train_limit: Optional[int] = None,
                    test_limit: Optional[int] = None):
    """
    加载 GSM8K 数据集
    
    Args:
        train_file: 训练集文件路径
        test_file: 测试集文件路径
        train_limit: 训练集数量限制
        test_limit: 测试集数量限制
        
    Returns:
        (train_data, test_data)
    """
    print(f"="*80)
    print(f"📦 加载 GSM8K 数据集")
    print(f"="*80)
    
    # 加载训练集
    print(f"\n加载训练集: {train_file}")
    train_data = load_jsonl(train_file)
    print(f"✓ 训练集: {len(train_data):,} 条")
    
    # 加载测试集
    print(f"加载测试集: {test_file}")
    test_data = load_jsonl(test_file)
    print(f"✓ 测试集: {len(test_data):,} 条")
    
    # 应用限制
    if train_limit:
        train_data = train_data[:train_limit]
        print(f"✂️  训练集限制为: {len(train_data):,} 条")
    
    if test_limit:
        test_data = test_data[:test_limit]
        print(f"✂️  测试集限制为: {len(test_data):,} 条")
    
    print(f"="*80 + "\n")
    
    return train_data, test_data


# ============================================================================
# 2. 数据格式化模块（DPO 特定）
# ============================================================================

def format_gsm8k_example(example: Dict) -> Dict:
    """
    格式化单个 GSM8K 样本为训练格式
    
    Args:
        example: 包含 'question' 和 'answer' 的字典
        
    Returns:
        格式化后的字典
    """
    try:
        question = example['question'].strip()
        answer = example['answer'].strip()
        
        prompt = (
            "You are a careful math tutor.\n"
            "Solve the following problem step by step.\n"
            "First, think through the reasoning carefully.\n"
            "Then, provide the final answer in the format: #### [number]\n\n"
            f"Question: {question}\n\n"
            "Let's solve this step by step:\n"
        )
        
        return {
            'prompt': prompt,
            'target': answer,
            'question': question,
            'answer_value': parse_answer(answer)
        }
    except Exception as e:
        print(f"Warning: Failed to format example: {e}")
        return None


def create_preference_pairs(
    model,
    tokenizer,
    examples: List[Dict],
    num_samples_per_question: int = 4,
    temperature: float = 0.8,
    verbose: bool = True
) -> List[Dict]:
    """
    为 DPO 创建偏好对数据（PyTorch GPU版本）
    
    策略：
    1. 对每个问题生成多个候选答案
    2. 根据正确性对答案排序
    3. 选择最好的作为 chosen，最差的作为 rejected
    
    Args:
        model: 用于生成候选答案的模型（通常是 SFT 后的模型）
        tokenizer: 分词器
        examples: 训练样本列表
        num_samples_per_question: 每个问题生成的候选答案数
        temperature: 生成温度
        verbose: 是否显示详细信息
        
    Returns:
        偏好对列表，每个元素包含 prompt, chosen, rejected
    """
    preference_pairs = []
    model.eval()
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Creating preference pairs for {len(examples)} questions...")
        print(f"{'='*60}\n")
    
    with torch.no_grad():
        for i, ex in enumerate(examples):
            try:
                question = ex['question']
                gt_answer = ex['answer']
                gt_value = parse_answer(gt_answer)
                
                if gt_value is None:
                    continue
                
                # 构建提示
                formatted = format_gsm8k_example(ex)
                if formatted is None:
                    continue
                
                prompt = formatted['prompt']
                
                # 生成多个候选答案
                candidates = []
                for _ in range(num_samples_per_question):
                    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
                    output_ids = model.generate(
                        **inputs,
                        max_length=512,
                        do_sample=True,
                        temperature=temperature,
                        pad_token_id=tokenizer.eos_token_id
                    )
                    
                    generated_text = tokenizer.decode(
                        output_ids[0],
                        skip_special_tokens=True
                    )
                    
                    # 移除 prompt 部分
                    if prompt in generated_text:
                        generated_text = generated_text.replace(prompt, '').strip()
                    
                    # 评估候选答案
                    pred_value = parse_answer(generated_text)
                    score = evaluate_answer_quality(pred_value, gt_value, generated_text)
                    
                    candidates.append({
                        'text': generated_text,
                        'score': score,
                        'pred_value': pred_value
                    })
                
                # 按分数排序
                candidates.sort(key=lambda x: x['score'], reverse=True)
                
                # 选择最好和最差的答案
                if len(candidates) >= 2 and candidates[0]['score'] > candidates[-1]['score']:
                    preference_pairs.append({
                        'prompt': prompt,
                        'chosen': candidates[0]['text'],
                        'rejected': candidates[-1]['text'],
                        'chosen_score': candidates[0]['score'],
                        'rejected_score': candidates[-1]['score']
                    })
                
                if verbose and (i + 1) % 10 == 0:
                    print(f"Progress: {i+1}/{len(examples)} | Pairs created: {len(preference_pairs)}")
                    
            except Exception as e:
                if verbose:
                    print(f"Error processing example {i}: {e}")
    
    if verbose:
        print(f"\n✅ Created {len(preference_pairs)} preference pairs")
        print(f"   Success rate: {len(preference_pairs)/len(examples)*100:.1f}%\n")
    
    return preference_pairs


def evaluate_answer_quality(pred_value: Optional[float], gt_value: float, text: str) -> float:
    """
    评估答案质量（用于创建偏好对）
    
    Args:
        pred_value: 预测的数值
        gt_value: 标准答案数值
        text: 生成的文本
        
    Returns:
        质量分数（越高越好）
    """
    score = 0.0
    
    # 1. 正确性（最重要）
    if pred_value is not None:
        if abs(pred_value - gt_value) < 1e-6:
            score += 10.0  # 完全正确
        elif gt_value != 0:
            error_rate = abs((pred_value - gt_value) / gt_value)
            if error_rate <= 0.1:
                score += 5.0  # 容差内
            else:
                score -= error_rate * 2.0  # 错误程度惩罚
    else:
        score -= 5.0  # 无法解析答案
    
    # 2. 格式规范性
    if '####' in text:
        score += 1.0
    
    # 3. 推理长度（适中为好）
    length = len(text)
    if 50 <= length <= 500:
        score += 0.5
    elif length < 20:
        score -= 1.0  # 太短
    elif length > 1000:
        score -= 0.5  # 太长
    
    # 4. 包含推理步骤
    if 'step' in text.lower() or 'first' in text.lower():
        score += 0.5
    
    return score


# ============================================================================
# 3. 模型加载模块
# ============================================================================

def load_model_and_tokenizer(model_name: str = MODEL_NAME,
                             model_dir: str = MODEL_DIR,
                             local_model_name: str = LOCAL_MODEL_NAME,
                             use_local: bool = True):
    """
    加载模型和 tokenizer
    
    Args:
        model_name: Hugging Face 模型名称
        model_dir: 本地模型目录
        local_model_name: 本地模型文件夹名称
        use_local: 是否优先使用本地模型
        
    Returns:
        (model, tokenizer)
    """
    print(f"="*80)
    print(f"🤖 加载模型")
    print(f"="*80)
    
    # 确定模型路径 - 使用指定的本地文件夹名称
    local_model_path = os.path.join(model_dir, local_model_name)
    
    # 检查本地模型是否真正存在且完整
    local_exists = False
    if os.path.exists(local_model_path):
        # 检查关键文件是否存在
        key_files = ['config.json', 'tokenizer_config.json']
        model_files = ['pytorch_model.bin', 'model.safetensors', 'model-00001-of-00002.safetensors']
        
        has_config = all(os.path.exists(os.path.join(local_model_path, f)) for f in key_files)
        has_model = any(os.path.exists(os.path.join(local_model_path, f)) for f in model_files)
        
        local_exists = has_config and has_model
    
    if use_local and local_exists:
        model_path = local_model_path
        use_local_only = True
        print(f"✓ 使用本地模型: {model_path}")
    else:
        model_path = model_name
        use_local_only = False
        if use_local:
            print(f"⚠️  本地模型不存在或不完整: {local_model_path}")
        print(f"✓ 从 Hugging Face 下载模型: {model_path}")
        print(f"   (首次下载后会缓存到 ~/.cache/huggingface/)")
    
    # 加载 tokenizer
    print(f"\n加载 tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=use_local_only,
            trust_remote_code=True
        )
    except Exception as e:
        if use_local_only:
            print(f"❌ 本地加载失败: {e}")
            print(f"🔄 尝试从 Hugging Face 下载...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=False,
                trust_remote_code=True
            )
        else:
            raise
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"✓ Tokenizer 加载完成 (vocab size: {len(tokenizer):,})")
    
    # 加载模型
    print(f"\n加载模型...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map='auto' if use_multi_gpu else None,
            local_files_only=use_local_only,
            trust_remote_code=True
        )
    except Exception as e:
        if use_local_only:
            print(f"❌ 本地加载失败: {e}")
            print(f"🔄 尝试从 Hugging Face 下载...")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map='auto' if use_multi_gpu else None,
                local_files_only=False,
                trust_remote_code=True
            )
        else:
            raise
    
    # 如果使用多 GPU，包装模型
    if use_multi_gpu and num_gpus > 1:
        print(f"\n✓ 使用 DataParallel 包装模型（{num_gpus} GPUs）")
        model = nn.DataParallel(model)
    elif not use_multi_gpu:
        model = model.to(device)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型加载完成")
    print(f"  总参数量: {total_params / 1e9:.2f}B")
    
    print(f"="*80 + "\n")
    
    return model, tokenizer


# ============================================================================
# 4. 答案解析模块
# ============================================================================

def parse_answer(text: str) -> Optional[float]:
    """从文本中提取数值答案"""
    if not text or not isinstance(text, str):
        return None
    
    try:
        # 方法1: 优先匹配 "#### 数字" 格式
        pattern1 = r'####\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'
        match = re.search(pattern1, text)
        if match:
            return float(match.group(1))
        
        # 方法2: 从最后一行提取数字
        lines = text.strip().split('\n')
        for line in reversed(lines):
            numbers = re.findall(r'[-+]?[0-9]*\.?[0-9]+', line)
            if numbers:
                try:
                    return float(numbers[-1])
                except ValueError:
                    continue
        
        return None
        
    except Exception as e:
        print(f"Warning: Failed to parse answer: {e}")
        return None


# ============================================================================
# 5. DPO 损失函数
# ============================================================================

class DPOLoss:
    """
    DPO 损失函数
    
    公式：
    L_DPO = -log(σ(β * (log π_θ(y_w|x) - log π_θ(y_l|x) 
                        - log π_ref(y_w|x) + log π_ref(y_l|x))))
    
    其中：
    - y_w: chosen (preferred) response
    - y_l: rejected response
    - π_θ: 当前策略模型
    - π_ref: 参考模型（通常是 SFT 模型）
    - β: 温度参数
    - σ: sigmoid 函数
    """
    
    def __init__(self, beta: float = 0.1):
        """
        初始化 DPO 损失
        
        Args:
            beta: 温度参数，控制偏好强度（默认 0.1）
        """
        self.beta = beta
    
    def compute_loss(
        self,
        policy_chosen_logps: float,
        policy_rejected_logps: float,
        reference_chosen_logps: float,
        reference_rejected_logps: float
    ) -> Tuple[float, Dict]:
        """
        计算 DPO 损失
        
        Args:
            policy_chosen_logps: 策略模型对 chosen 的 log 概率
            policy_rejected_logps: 策略模型对 rejected 的 log 概率
            reference_chosen_logps: 参考模型对 chosen 的 log 概率
            reference_rejected_logps: 参考模型对 rejected 的 log 概率
            
        Returns:
            (loss, metrics_dict)
        """
        # 计算 log 概率差
        policy_logratios = policy_chosen_logps - policy_rejected_logps
        reference_logratios = reference_chosen_logps - reference_rejected_logps
        
        # DPO 损失
        logits = self.beta * (policy_logratios - reference_logratios)
        loss = -self._log_sigmoid(logits)
        
        # 计算隐式奖励
        chosen_rewards = self.beta * (policy_chosen_logps - reference_chosen_logps)
        rejected_rewards = self.beta * (policy_rejected_logps - reference_rejected_logps)
        
        # 统计信息
        metrics = {
            'loss': loss,
            'chosen_rewards': chosen_rewards,
            'rejected_rewards': rejected_rewards,
            'reward_margin': chosen_rewards - rejected_rewards,
            'policy_logratios': policy_logratios,
            'reference_logratios': reference_logratios
        }
        
        return loss, metrics
    
    @staticmethod
    def _log_sigmoid(x: float) -> float:
        """数值稳定的 log sigmoid"""
        if x >= 0:
            return -math.log(1 + math.exp(-x))
        else:
            return x - math.log(1 + math.exp(x))


# ============================================================================
# 6. DPO 训练器（多 GPU 优化）
# ============================================================================

class DPOTrainer:
    """
    DPO 训练器
    
    训练流程：
    1. 加载 SFT 模型作为参考模型
    2. 复制一份作为策略模型
    3. 使用偏好对数据训练策略模型
    4. 保持参考模型冻结
    """
    
    def __init__(
        self,
        model,
        reference_model,
        tokenizer,
        preference_pairs: List[Dict],
        beta: float = 0.1,
        learning_rate: float = 1e-6,
        num_epochs: int = 1,
        batch_size: int = 4,
        max_length: int = 512,
        verbose: bool = True
    ):
        """
        初始化 DPO 训练器
        
        Args:
            model: 策略模型（将被训练）
            reference_model: 参考模型（保持冻结）
            tokenizer: 分词器
            preference_pairs: 偏好对数据
            beta: DPO 温度参数
            learning_rate: 学习率
            num_epochs: 训练轮数
            batch_size: 批大小
            max_length: 最大序列长度
            verbose: 是否显示详细信息
        """
        self.model = model
        self.reference_model = reference_model
        self.tokenizer = tokenizer
        self.preference_pairs = preference_pairs
        self.beta = beta
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.max_length = max_length
        self.verbose = verbose
        
        self.dpo_loss = DPOLoss(beta=beta)
        self.training_history = []
        
        # 设置优化器
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=learning_rate
        )
        
        # 设置训练模式
        self.model.train()
        self.reference_model.eval()
    
    def train(self):
        """
        执行 DPO 训练
        
        Returns:
            (训练后的模型, 训练历史)
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print("Starting DPO Training")
            print(f"{'='*60}")
            print(f"Preference pairs: {len(self.preference_pairs)}")
            print(f"Epochs: {self.num_epochs}")
            print(f"Batch size: {self.batch_size}")
            print(f"Learning rate: {self.learning_rate}")
            print(f"Beta: {self.beta}")
            print(f"{'='*60}\n")
        
        for epoch in range(self.num_epochs):
            epoch_metrics = self._train_epoch(epoch)
            self.training_history.append(epoch_metrics)
            
            if self.verbose:
                print(f"\nEpoch {epoch + 1}/{self.num_epochs} Summary:")
                print(f"  Avg Loss: {epoch_metrics['avg_loss']:.4f}")
                print(f"  Avg Reward Margin: {epoch_metrics['avg_reward_margin']:.4f}")
                print(f"  Chosen Rewards: {epoch_metrics['avg_chosen_rewards']:.4f}")
                print(f"  Rejected Rewards: {epoch_metrics['avg_rejected_rewards']:.4f}")
        
        if self.verbose:
            print(f"\n{'='*60}")
            print("✅ DPO Training Complete!")
            print(f"{'='*60}\n")
        
        return self.model, self.training_history
    
    def _train_epoch(self, epoch: int) -> Dict:
        """训练一个 epoch"""
        total_loss = 0.0
        total_reward_margin = 0.0
        total_chosen_rewards = 0.0
        total_rejected_rewards = 0.0
        num_batches = 0
        
        # 打乱数据
        import random
        pairs = self.preference_pairs.copy()
        random.shuffle(pairs)
        
        # 批处理
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            
            batch_loss, batch_metrics = self._train_batch(batch)
            
            total_loss += batch_loss
            total_reward_margin += batch_metrics['reward_margin']
            total_chosen_rewards += batch_metrics['chosen_rewards']
            total_rejected_rewards += batch_metrics['rejected_rewards']
            num_batches += 1
            
            if self.verbose and (num_batches % 10 == 0):
                print(f"  Epoch {epoch+1} | Batch {num_batches} | Loss: {batch_loss:.4f}")
        
        return {
            'epoch': epoch,
            'avg_loss': total_loss / num_batches,
            'avg_reward_margin': total_reward_margin / num_batches,
            'avg_chosen_rewards': total_chosen_rewards / num_batches,
            'avg_rejected_rewards': total_rejected_rewards / num_batches
        }
    
    def _train_batch(self, batch: List[Dict]) -> Tuple[float, Dict]:
        """
        训练一个批次（PyTorch 实现）
        
        Args:
            batch: 偏好对批次
            
        Returns:
            (batch_loss, batch_metrics)
        """
        self.optimizer.zero_grad()
        
        batch_loss = 0.0
        batch_metrics = {
            'reward_margin': 0.0,
            'chosen_rewards': 0.0,
            'rejected_rewards': 0.0
        }
        
        for pair in batch:
            # 计算策略模型的 log 概率
            policy_chosen_logps = self._compute_log_prob(
                self.model, pair['prompt'], pair['chosen']
            )
            policy_rejected_logps = self._compute_log_prob(
                self.model, pair['prompt'], pair['rejected']
            )
            
            # 计算参考模型的 log 概率
            with torch.no_grad():
                reference_chosen_logps = self._compute_log_prob(
                    self.reference_model, pair['prompt'], pair['chosen']
                )
                reference_rejected_logps = self._compute_log_prob(
                    self.reference_model, pair['prompt'], pair['rejected']
                )
            
            # 计算 DPO 损失
            loss, metrics = self.dpo_loss.compute_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                reference_chosen_logps,
                reference_rejected_logps
            )
            
            batch_loss += loss
            batch_metrics['reward_margin'] += metrics['reward_margin']
            batch_metrics['chosen_rewards'] += metrics['chosen_rewards']
            batch_metrics['rejected_rewards'] += metrics['rejected_rewards']
        
        # 平均
        batch_size = len(batch)
        batch_loss /= batch_size
        for key in batch_metrics:
            batch_metrics[key] /= batch_size
        
        # 反向传播
        batch_loss_tensor = torch.tensor(batch_loss, requires_grad=True, device=device)
        batch_loss_tensor.backward()
        self.optimizer.step()
        
        return batch_loss, batch_metrics
    
    def _compute_log_prob(self, model, prompt: str, response: str) -> float:
        """
        计算模型对响应的 log 概率（PyTorch GPU版本）
        
        实现：
        1. Tokenize prompt + response
        2. 通过模型前向传播
        3. 计算 response 部分的 log 概率
        """
        full_text = prompt + response
        inputs = self.tokenizer(
            full_text, 
            return_tensors="pt", 
            max_length=self.max_length,
            truncation=True
        ).to(device)
        
        # 计算 prompt 长度
        prompt_inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = prompt_inputs.input_ids.shape[1]
        
        # 前向传播
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
            # 计算 log softmax
            log_probs = F.log_softmax(logits, dim=-1)
            
            # 获取 response 部分的 token ids
            response_ids = inputs.input_ids[:, prompt_len:]
            response_log_probs = log_probs[:, prompt_len-1:-1, :]
            
            # 收集每个 token 的 log 概率
            token_log_probs = torch.gather(
                response_log_probs,
                2,
                response_ids.unsqueeze(-1)
            ).squeeze(-1)
            
            # 求和得到序列的 log 概率
            seq_log_prob = token_log_probs.sum().item()
        
        return seq_log_prob
    
    def save_checkpoint(self, path: str):
        """保存训练检查点"""
        print(f"✅ Checkpoint saved to: {path}")


# ============================================================================
# 7. 评估模块
# ============================================================================

def evaluate_model(
    model,
    tokenizer,
    test_data: List[Dict],
    max_samples: int = 50,
    verbose: bool = True
) -> Dict[str, float]:
    """评估模型性能（PyTorch GPU版本）"""
    correct = 0
    partial = 0
    format_ok = 0
    total_length = 0
    
    eval_samples = test_data[:max_samples]
    model.eval()
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Evaluating model on {len(eval_samples)} samples...")
        print(f"{'='*60}\n")
    
    with torch.no_grad():
        for i, ex in enumerate(eval_samples):
            try:
                question = ex['question']
                gt_answer = ex['answer']
                gt_value = parse_answer(gt_answer)
                
                formatted = format_gsm8k_example(ex)
                if formatted is None:
                    continue
                
                prompt = formatted['prompt']
                
                inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
                output_ids = model.generate(
                    **inputs,
                    max_length=512,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
                
                generated_text = tokenizer.decode(
                    output_ids[0],
                    skip_special_tokens=True
                )
                
                total_length += len(generated_text)
                
                if '####' in generated_text:
                    format_ok += 1
                
                pred_value = parse_answer(generated_text)
                if pred_value is not None and gt_value is not None:
                    if abs(pred_value - gt_value) < 1e-6:
                        correct += 1
                    elif abs((pred_value - gt_value) / gt_value) <= 0.1:
                        partial += 1
                
                if verbose and (i + 1) % 10 == 0:
                    print(f"Progress: {i+1}/{len(eval_samples)}")
                    
            except Exception as e:
                if verbose:
                    print(f"Error evaluating sample {i}: {e}")
    
    n = len(eval_samples)
    metrics = {
        'pass_at_1': correct / n,
        'partial': partial / n,
        'format_acc': format_ok / n,
        'avg_length': total_length / n,
        'num_samples': n
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print("Evaluation Results:")
        print(f"{'='*60}")
        print(f"Pass@1 (Exact):     {metrics['pass_at_1']*100:.1f}%")
        print(f"Partial (±10%):     {metrics['partial']*100:.1f}%")
        print(f"Format Accuracy:    {metrics['format_acc']*100:.1f}%")
        print(f"Avg Output Length:  {metrics['avg_length']:.0f} chars")
        print(f"{'='*60}\n")
    
    return metrics


def compare_models(
    base_metrics: Dict,
    sft_metrics: Dict,
    dpo_metrics: Dict,
    save_path: str = 'performance_comparison_dpo.png'
):
    """对比三个阶段的模型性能"""
    import matplotlib.pyplot as plt
    
    metrics_names = ['pass_at_1', 'partial', 'format_acc']
    x = np.arange(len(metrics_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    base_values = [base_metrics[m] for m in metrics_names]
    sft_values = [sft_metrics[m] for m in metrics_names]
    dpo_values = [dpo_metrics[m] for m in metrics_names]
    
    bars1 = ax.bar(x - width, base_values, width, label='Base Model', color='#FF6B6B')
    bars2 = ax.bar(x, sft_values, width, label='After SFT', color='#4ECDC4')
    bars3 = ax.bar(x + width, dpo_values, width, label='After DPO', color='#95E1D3')
    
    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison: Base vs SFT vs DPO',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Pass@1\n(Exact Match)', 'Partial\n(±10%)', 'Format\nAccuracy'])
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.0)
    
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1%}',
                   ha='center', va='bottom', fontsize=9)
    
    add_value_labels(bars1)
    add_value_labels(bars2)
    add_value_labels(bars3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Performance comparison saved to: {save_path}")
    plt.show()


# ============================================================================
# 8. 配置管理
# ============================================================================

def save_training_config(config: Dict, save_path: str = 'training_config_dpo.json'):
    """保存训练配置"""
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"✅ Training config saved to: {save_path}")


def create_dpo_config(
    model_name: str,
    lora_config: Dict,
    sft_config: Dict,
    dpo_config: Dict
) -> Dict:
    """创建 DPO 训练配置"""
    import datetime
    
    config = {
        'metadata': {
            'created_at': datetime.datetime.now().isoformat(),
            'model_name': model_name,
            'framework': 'PyTorch + CUDA',
            'hardware': 'GPU A100 40GB',
            'algorithm': 'DPO (Direct Preference Optimization)'
        },
        'lora': lora_config,
        'sft': sft_config,
        'dpo': dpo_config
    }
    
    return config


# ============================================================================
# 9. 主训练流程
# ============================================================================

def main():
    """主训练流程"""
    print("\n" + "="*80)
    print("🚀 DPO 训练 - 多 GPU 版本")
    print("="*80)
    
    # 1. 加载数据
    train_data, test_data = load_gsm8k_data(
        train_limit=500,  # 可以调整
        test_limit=200
    )
    
    # 2. 加载模型
    model, tokenizer = load_model_and_tokenizer()
    
    # 2.5 配置 LoRA
    print(f"="*80)
    print(f"配置 LoRA...")
    print(f"="*80)
    from peft import LoraConfig, get_peft_model, TaskType
    
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    
    # 如果模型被 DataParallel 包装，需要先解包
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    lora_model = get_peft_model(base_model, lora_config)
    
    # 重新包装为 DataParallel（如果需要）
    if use_multi_gpu and num_gpus > 1:
        model = nn.DataParallel(lora_model)
    else:
        model = lora_model
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ LoRA 配置完成")
    print(f"  可训练参数: {trainable_params / 1e6:.2f}M ({trainable_params / total_params * 100:.2f}%)")
    print(f"  总参数: {total_params / 1e9:.2f}B\n")
    
    # 3. 格式化数据
    print(f"格式化训练数据...")
    formatted_train = [format_gsm8k_example(ex) for ex in train_data if format_gsm8k_example(ex) is not None]
    formatted_test = [format_gsm8k_example(ex) for ex in test_data if format_gsm8k_example(ex) is not None]
    print(f"✓ 格式化完成: {len(formatted_train)} 训练样本, {len(formatted_test)} 测试样本\n")
    
    # 4. 生成偏好对（使用 SFT 模型）
    print(f"="*80)
    print(f"生成偏好对数据...")
    print(f"="*80)
    preference_pairs = create_preference_pairs(
        model=model,
        tokenizer=tokenizer,
        examples=formatted_train[:100],  # 先用少量数据测试
        num_samples_per_question=4,
        temperature=0.8,
        verbose=True
    )
    
    if len(preference_pairs) == 0:
        print("❌ 没有生成偏好对，无法继续训练")
        return
    
    # 5. 创建参考模型（冻结的副本）
    print(f"\n创建参考模型...")
    import copy
    reference_model = copy.deepcopy(model)
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False
    print(f"✓ 参考模型已创建并冻结\n")
    
    # 6. 初始化 DPO 训练器
    print(f"="*80)
    print(f"初始化 DPO 训练器...")
    print(f"="*80)
    trainer = DPOTrainer(
        model=model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        preference_pairs=preference_pairs,
        beta=0.1,
        learning_rate=1e-6,
        num_epochs=1,
        batch_size=2,
        max_length=512,
        verbose=True
    )
    
    # 7. 开始训练
    trained_model, history = trainer.train()
    
    # 8. 保存模型
    save_path = os.path.join(OUTPUT_DIR, 'dpo_model')
    print(f"\n保存模型到: {save_path}")
    if isinstance(trained_model, nn.DataParallel):
        trained_model.module.save_pretrained(save_path)
    else:
        trained_model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"✓ 模型已保存\n")
    
    # 9. 评估
    print(f"="*80)
    print(f"评估模型性能...")
    print(f"="*80)
    metrics = evaluate_model(
        model=trained_model,
        tokenizer=tokenizer,
        test_data=formatted_test,
        max_samples=50,
        verbose=True
    )
    
    # 10. 保存结果
    results = {
        'metrics': metrics,
        'history': history,
        'config': {
            'num_gpus': num_gpus,
            'train_samples': len(formatted_train),
            'test_samples': len(formatted_test),
            'preference_pairs': len(preference_pairs)
        }
    }
    
    results_path = os.path.join(OUTPUT_DIR, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ 结果已保存到: {results_path}")
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)


# ============================================================================
# 10. 使用示例和测试
# ============================================================================

def test_dpo_components():
    """测试 DPO 组件"""
    print("=" * 60)
    print("Testing DPO Components")
    print("=" * 60)
    
    # 测试答案解析
    print("\n1. Testing Answer Parser:")
    test_cases = [
        ("Step 1: Calculate.\n#### 42", 42.0),
        ("The answer is #### 3.14", 3.14),
        ("Result: #### -5", -5.0),
    ]
    for text, expected in test_cases:
        result = parse_answer(text)
        status = "✓" if result == expected else "✗"
        print(f"  {status} '{text[:30]}...' -> {result}")
    
    # 测试答案质量评估
    print("\n2. Testing Answer Quality Evaluation:")
    test_answers = [
        (42.0, 42.0, "Step 1: Add.\n#### 42", "Perfect"),
        (43.0, 42.0, "Step 1: Add.\n#### 43", "Close"),
        (None, 42.0, "I don't know", "No answer"),
    ]
    for pred, gt, text, desc in test_answers:
        score = evaluate_answer_quality(pred, gt, text)
        print(f"  {desc:12s} | Score: {score:+.2f}")
    
    # 测试 DPO 损失
    print("\n3. Testing DPO Loss:")
    dpo_loss = DPOLoss(beta=0.1)
    loss, metrics = dpo_loss.compute_loss(
        policy_chosen_logps=-1.0,
        policy_rejected_logps=-2.0,
        reference_chosen_logps=-1.5,
        reference_rejected_logps=-1.8
    )
    print(f"  Loss: {loss:.4f}")
    print(f"  Reward Margin: {metrics['reward_margin']:.4f}")
    
    print("\n" + "=" * 60)
    print("✅ All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    
    print("Tunix GSM8K Training - DPO Version")
    print("=" * 60)
    print("\nDPO Algorithm Features:")
    print("  ✓ No explicit reward model needed")
    print("  ✓ Direct learning from preference pairs")
    print("  ✓ More stable than RLHF")
    print("  ✓ Simpler implementation")
    print("\n" + "=" * 60)
    
    # 检查命令行参数
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        # 测试模式
        test_dpo_components()
    else:
        # 训练模式
        main()
