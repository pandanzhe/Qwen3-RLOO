"""
Dataset loader for GSM8K - GPU 版本（使用镜像站）

解决 Hugging Face 访问问题：
1. 使用国内镜像站 hf-mirror.com
2. 支持离线加载（如果已下载）
3. 提供手动下载指南

Usage:
    python GPU_train/loader_gpu_mirror.py
"""

import os
import re
import json
from typing import Dict, List, Optional
from datasets import load_dataset

# ============================================================================
# 配置镜像站（解决网络问题）
# ============================================================================

# 方法 1: 使用环境变量（推荐）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 方法 2: 也可以在代码中设置
# import datasets
# datasets.config.HF_ENDPOINT = 'https://hf-mirror.com'

print("="*80)
print("🌐 网络配置")
print("="*80)
print(f"使用 Hugging Face 镜像站: {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}")
print("这将解决中国大陆访问 Hugging Face 的网络问题")
print("="*80 + "\n")


# ============================================================================
# 数据格式化函数
# ============================================================================

def format_gsm8k_example(example: Dict) -> Dict:
    """格式化单个 GSM8K 样本"""
    question = example.get('question', '').strip()
    answer = example.get('answer', '').strip()
    
    prompt = (
        'You are a careful math tutor.\n'
        'Solve the following problem step by step. '
        'First think through the reasoning, then give the final answer.\n\n'
        f'Question: {question}\n\n'
    )
    
    return {
        'prompt': prompt,
        'target': answer,
        'question': question
    }


def parse_answer(text: str) -> Optional[float]:
    """从文本中提取数值答案"""
    if not text or not isinstance(text, str):
        return None
    
    try:
        # 方法1: 匹配 "#### 数字" 格式
        pattern = r'####\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'
        match = re.search(pattern, text)
        if match:
            return float(match.group(1))
        
        # 方法2: 从最后一行提取数字
        lines = text.strip().splitlines()
        for line in reversed(lines):
            numbers = re.findall(r'[-+]?[0-9]*\.?[0-9]+', line)
            if numbers:
                try:
                    return float(numbers[-1])
                except ValueError:
                    continue
        
        return None
    except Exception:
        return None


# ============================================================================
# 数据加载（带重试和镜像站支持）
# ============================================================================

def load_gsm8k_with_retry(max_retries: int = 3):
    """
    加载 GSM8K 数据集（带重试机制）
    
    Args:
        max_retries: 最大重试次数
        
    Returns:
        (train_data, test_data) 或 None
    """
    print("="*80)
    print("📦 加载 GSM8K 数据集")
    print("="*80)
    
    for attempt in range(max_retries):
        try:
            print(f"\n尝试 {attempt + 1}/{max_retries}...")
            
            # 加载数据集
            gsm8k = load_dataset('openai/gsm8k', 'main')
            train_data = gsm8k['train']
            test_data = gsm8k['test']
            
            print(f"✅ 数据集加载成功！")
            print(f"   训练集: {len(train_data):,} 条")
            print(f"   测试集: {len(test_data):,} 条")
            
            return train_data, test_data
            
        except Exception as e:
            error_msg = str(e)
            print(f"❌ 加载失败: {error_msg[:200]}...")
            
            if attempt < max_retries - 1:
                print(f"   等待 3 秒后重试...")
                import time
                time.sleep(3)
            else:
                print(f"\n所有重试均失败。")
                print_network_troubleshooting()
                return None, None
    
    return None, None


def print_network_troubleshooting():
    """打印网络问题排查指南"""
    print("\n" + "="*80)
    print("🔧 网络问题排查指南")
    print("="*80)
    
    print("\n【方案 1】使用镜像站（已自动配置）")
    print("  本脚本已自动配置使用 hf-mirror.com")
    print("  如果仍然失败，请尝试其他方案")
    
    print("\n【方案 2】使用代理")
    print("  如果你有代理，可以设置：")
    print("  ```python")
    print("  import os")
    print("  os.environ['HTTP_PROXY'] = 'http://your-proxy:port'")
    print("  os.environ['HTTPS_PROXY'] = 'http://your-proxy:port'")
    print("  ```")
    
    print("\n【方案 3】手动下载数据集")
    print("  1. 访问镜像站: https://hf-mirror.com/datasets/openai/gsm8k")
    print("  2. 下载数据文件到本地")
    print("  3. 使用离线加载：")
    print("     ```python")
    print("     from datasets import load_from_disk")
    print("     dataset = load_from_disk('./local_gsm8k_path')")
    print("     ```")
    
    print("\n【方案 4】使用预下载的数据")
    print("  如果你已经下载过数据，可以使用缓存：")
    print("  ```python")
    print("  # 数据会缓存在 ~/.cache/huggingface/datasets/")
    print("  # 检查是否已有缓存")
    print("  cache_dir = os.path.expanduser('~/.cache/huggingface/datasets/')")
    print("  print(os.listdir(cache_dir))")
    print("  ```")
    
    print("\n【方案 5】使用 ModelScope（国内平台）")
    print("  ```python")
    print("  # 安装 modelscope")
    print("  # pip install modelscope")
    print("  from modelscope import MsDataset")
    print("  dataset = MsDataset.load('gsm8k', split='train')")
    print("  ```")
    
    print("\n" + "="*80)


# ============================================================================
# 离线加载支持
# ============================================================================

def check_cached_dataset():
    """检查是否有缓存的数据集"""
    cache_dir = os.path.expanduser('~/.cache/huggingface/datasets/')
    
    print("\n" + "="*80)
    print("🔍 检查本地缓存")
    print("="*80)
    
    if os.path.exists(cache_dir):
        print(f"缓存目录: {cache_dir}")
        
        try:
            items = os.listdir(cache_dir)
            gsm8k_items = [item for item in items if 'gsm8k' in item.lower()]
            
            if gsm8k_items:
                print(f"\n✅ 找到 GSM8K 缓存:")
                for item in gsm8k_items:
                    print(f"   - {item}")
                print("\n可以尝试离线加载")
                return True
            else:
                print("\n❌ 未找到 GSM8K 缓存")
                return False
        except Exception as e:
            print(f"\n⚠️  无法读取缓存目录: {e}")
            return False
    else:
        print(f"❌ 缓存目录不存在: {cache_dir}")
        return False


def load_gsm8k_offline():
    """尝试离线加载数据集"""
    print("\n" + "="*80)
    print("📂 尝试离线加载")
    print("="*80)
    
    try:
        # 尝试从缓存加载
        gsm8k = load_dataset('openai/gsm8k', 'main', download_mode='reuse_cache_if_exists')
        train_data = gsm8k['train']
        test_data = gsm8k['test']
        
        print(f"✅ 离线加载成功！")
        print(f"   训练集: {len(train_data):,} 条")
        print(f"   测试集: {len(test_data):,} 条")
        
        return train_data, test_data
        
    except Exception as e:
        print(f"❌ 离线加载失败: {e}")
        return None, None


# ============================================================================
# 主加载函数（智能选择加载方式）
# ============================================================================

def load_gsm8k_smart():
    """
    智能加载 GSM8K 数据集
    
    策略：
    1. 先检查本地缓存
    2. 如果有缓存，尝试离线加载
    3. 如果没有缓存或离线加载失败，使用镜像站在线加载
    
    Returns:
        (train_data, test_data) 或 (None, None)
    """
    print("\n" + "="*80)
    print("🚀 智能加载 GSM8K 数据集")
    print("="*80)
    
    # 1. 检查缓存
    has_cache = check_cached_dataset()
    
    # 2. 如果有缓存，尝试离线加载
    if has_cache:
        print("\n尝试使用缓存...")
        train_data, test_data = load_gsm8k_offline()
        if train_data is not None:
            return train_data, test_data
    
    # 3. 在线加载（使用镜像站）
    print("\n使用镜像站在线加载...")
    train_data, test_data = load_gsm8k_with_retry(max_retries=3)
    
    return train_data, test_data


# ============================================================================
# 数据保存
# ============================================================================

def save_jsonl(items: List[Dict], path: str):
    """保存数据为 JSONL 格式"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"✓ 已保存 {len(items)} 条数据到 {path}")


def download_and_prepare(
    save_dir: str = './Data',
    train_limit: Optional[int] = None,
    test_limit: Optional[int] = None
):
    """
    下载并准备 GSM8K 数据集（使用镜像站）
    
    Args:
        save_dir: 保存目录
        train_limit: 训练集数量限制
        test_limit: 测试集数量限制
        
    Returns:
        (train_path, test_path) 或 (None, None)
    """
    # 智能加载数据
    train_data, test_data = load_gsm8k_smart()
    
    if train_data is None or test_data is None:
        print("\n❌ 数据加载失败，无法继续")
        return None, None
    
    # 应用数量限制
    if train_limit:
        train_data = train_data.select(range(min(train_limit, len(train_data))))
        print(f"\n✂️  训练集限制为: {len(train_data):,} 条")
    
    if test_limit:
        test_data = test_data.select(range(min(test_limit, len(test_data))))
        print(f"✂️  测试集限制为: {len(test_data):,} 条")
    
    # 格式化数据
    print(f'\n格式化数据...')
    formatted_train = [format_gsm8k_example(x) for x in train_data]
    formatted_test = [format_gsm8k_example(x) for x in test_data]
    
    # 保存文件
    os.makedirs(save_dir, exist_ok=True)
    train_path = os.path.join(save_dir, 'gsm8k_train.jsonl')
    test_path = os.path.join(save_dir, 'gsm8k_test.jsonl')
    sample_path = os.path.join(save_dir, 'gsm8k_sample.jsonl')
    
    save_jsonl(formatted_train, train_path)
    save_jsonl(formatted_test, test_path)
    save_jsonl(formatted_train[:10], sample_path)
    
    print(f'\n' + "="*80)
    print('✅ 数据准备完成！')
    print("="*80)
    print(f'   训练集: {train_path}')
    print(f'   测试集: {test_path}')
    print(f'   示例集: {sample_path}')
    
    return train_path, test_path


# ============================================================================
# 主函数
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("GSM8K 数据集下载与准备 - GPU 版本（镜像站）")
    print("="*80)
    print("\n解决方案:")
    print("  ✓ 使用 hf-mirror.com 镜像站")
    print("  ✓ 支持离线加载（如果已下载）")
    print("  ✓ 自动重试机制")
    print("="*80 + "\n")
    
    # 设置保存目录
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_dir = os.path.join(base_dir, 'Data')
    
    # 下载并准备数据
    train_path, test_path = download_and_prepare(
        save_dir=data_dir,
        train_limit=None,  # None 表示使用全部数据
        test_limit=None
    )
    
    if train_path and test_path:
        print('\n' + "="*80)
        print('🎉 成功！可以开始训练了')
        print("="*80)
    else:
        print('\n' + "="*80)
        print('❌ 失败！请查看上面的排查指南')
        print("="*80)
