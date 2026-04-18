"""
WD14 Tagger API - 分割模型版本 + 向量数据库缓存
使用拆分后的特征提取器和分类器，支持特征向量缓存
"""

import os
import sys
import base64
import json
import hashlib
import argparse
from io import BytesIO
from typing import Dict, Tuple, List, Optional
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Form, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.formparsers import MultiPartParser

# 向量数据库
try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    print("警告: chromadb 未安装，向量缓存功能将不可用")
    print("安装命令: pip install chromadb")


# ============================================================================
# 配置
# ============================================================================

class Config:
    """全局配置"""
    # 模型路径配置
    MODEL_DIR = './model'
    DEFAULT_MODEL = 'vit'
    
    # 是否使用分割模型
    USE_SPLIT_MODELS = True
    
    # 向量数据库配置
    VECTOR_DB_ENABLED = True
    VECTOR_DB_PATH = './vector_db'
    VECTOR_DB_COLLECTION = 'wd14_features'

    # 服务器配置
    HOST = '0.0.0.0'
    PORT = 8086

    # 推理配置
    GPU_MEM_LIMIT = 2 * 1024 * 1024 * 1024  # 2GB
    EXECUTION_PROVIDERS = []  # 将在下面自动检测
    DEVICE_ID = 0  # DirectML/CUDA 设备 ID
    
    # 配置文件路径
    CONFIG_FILE = None
    
    @classmethod
    def get_dml_device_info(cls) -> dict:
        """获取 DirectML 设备信息（仅用于显示，不创建会话）"""
        try:
            dml_visible_devices = os.environ.get('DML_VISIBLE_DEVICES')
            if dml_visible_devices:
                return {
                    'device_id': int(dml_visible_devices),
                    'note': '由 DML_VISIBLE_DEVICES 指定'
                }
            elif cls.DEVICE_ID is not None and cls.DEVICE_ID >= 0:
                return {
                    'device_id': cls.DEVICE_ID,
                    'note': '来自配置文件'
                }
            else:
                return {
                    'device_id': 0,
                    'note': '默认设备'
                }
        except Exception as e:
            print(f"⚠ 获取设备信息失败：{e}")
            return {}
    
    @classmethod
    def detect_hardware(cls):
        """自动检测硬件并配置最优的执行提供者"""
        try:
            import onnxruntime as ort
            available_providers = ort.get_available_providers()
            
            # 优先级：CUDA > DML > CPU
            if 'CUDAExecutionProvider' in available_providers:
                cls.EXECUTION_PROVIDERS = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                print("检测到 NVIDIA GPU，使用 CUDA Execution Provider")
            elif 'DmlExecutionProvider' in available_providers:
                cls.EXECUTION_PROVIDERS = ['DmlExecutionProvider', 'CPUExecutionProvider']
                print("检测到 DirectML 兼容设备，使用 Dml Execution Provider")
            else:
                cls.EXECUTION_PROVIDERS = ['CPUExecutionProvider']
                print("未检测到 GPU，使用 CPU Execution Provider")
            
            return cls.EXECUTION_PROVIDERS
        except Exception as e:
            print(f"⚠ 硬件检测失败：{e}，回退到 CPU")
            cls.EXECUTION_PROVIDERS = ['CPUExecutionProvider']
            return cls.EXECUTION_PROVIDERS

    @classmethod
    def load_from_file(cls, config_path: str = None):
        """从配置文件加载配置"""
        if config_path is None:
            config_path = Path(__file__).parent / 'config.json'
        
        if not Path(config_path).exists():
            print(f"配置文件不存在：{config_path}，使用默认配置")
            return
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # 加载模型配置
            if 'model' in config:
                cls.MODEL_DIR = config['model'].get('model_dir', cls.MODEL_DIR)
                cls.DEFAULT_MODEL = config['model'].get('default_model', cls.DEFAULT_MODEL)
                cls.USE_SPLIT_MODELS = config['model'].get('use_split_models', cls.USE_SPLIT_MODELS)
            
            # 加载向量数据库配置
            if 'vector_db' in config:
                cls.VECTOR_DB_ENABLED = config['vector_db'].get('enabled', cls.VECTOR_DB_ENABLED)
                cls.VECTOR_DB_PATH = config['vector_db'].get('path', cls.VECTOR_DB_PATH)
                cls.VECTOR_DB_COLLECTION = config['vector_db'].get('collection', cls.VECTOR_DB_COLLECTION)
            
            # 加载服务器配置
            if 'server' in config:
                cls.HOST = config['server'].get('host', cls.HOST)
                cls.PORT = config['server'].get('port', cls.PORT)
            
            # 加载推理配置
            if 'inference' in config:
                cls.GPU_MEM_LIMIT = config['inference'].get('gpu_mem_limit', cls.GPU_MEM_LIMIT)
                cls.DEVICE_ID = config['inference'].get('device_id', cls.DEVICE_ID)
                cls.EXECUTION_PROVIDERS = config['inference'].get('execution_providers', cls.EXECUTION_PROVIDERS)
            
            # 允许环境变量覆盖配置文件
            cls.MODEL_DIR = os.environ.get('MODEL_DIR', cls.MODEL_DIR)
            cls.DEFAULT_MODEL = os.environ.get('DEFAULT_MODEL', cls.DEFAULT_MODEL)
            cls.HOST = os.environ.get('HOST', cls.HOST)
            cls.PORT = int(os.environ.get('PORT', cls.PORT))
            cls.GPU_MEM_LIMIT = int(os.environ.get('GPU_MEM_LIMIT', cls.GPU_MEM_LIMIT))
            
            # DML_VISIBLE_DEVICES 环境变量优先
            dml_visible_devices = os.environ.get('DML_VISIBLE_DEVICES')
            if dml_visible_devices:
                try:
                    device_ids = [int(x.strip()) for x in dml_visible_devices.split(',') if x.strip() and x.strip() != '-1']
                    if device_ids:
                        cls.DEVICE_ID = device_ids[0]
                except Exception as e:
                    print(f"警告：解析 DML_VISIBLE_DEVICES 失败：{e}")
            
            # 如果配置文件没有指定执行提供者，则自动检测
            if not cls.EXECUTION_PROVIDERS:
                cls.detect_hardware()
            
            cls.CONFIG_FILE = config_path
            print(f"已加载配置文件：{config_path}")
            
        except Exception as e:
            print(f"警告：加载配置文件失败：{e}，使用默认配置")


# =========================================================================
# Pydantic模型
# ============================================================================

class InterrogateResponse(BaseModel):
    """API 响应模型"""
    ratings: Dict[str, float]
    characters: Dict[str, float]
    tags: Dict[str, float]
    feature_vector: Optional[List[float]] = None  # 新增：特征向量
    cache_hit: bool = False  # 新增：是否命中缓存


class BatchInterrogateRequest(BaseModel):
    """批量推理请求模型"""
    images: List[str]  # base64 图像列表
    threshold: float = 0.0


class BatchImageResponse(BaseModel):
    """单张图像的批量响应"""
    ratings: Dict[str, float]
    characters: Dict[str, float]
    tags: Dict[str, float]
    feature_vector: Optional[List[float]] = None
    cache_hit: bool = False


class BatchInterrogateResponse(BaseModel):
    """批量推理响应模型"""
    results: List[BatchImageResponse]
    total: int
    batches: int


# ============================================================================
# 向量数据库管理器
# ============================================================================

class VectorDBManager:
    """向量数据库管理器 - 使用 ChromaDB"""
    
    def __init__(self, db_path: str = './vector_db', collection_name: str = 'wd14_features'):
        self.db_path = db_path
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self.enabled = False
        
        # 批量写入缓冲
        self.write_buffer = []
        self.buffer_size = 100  # 每100条写入一次
        
        # 备份路径
        self.backup_paths = [
            f"{db_path}_backup_1",
            f"{db_path}_backup_2"
        ]
        self.current_backup = 0  # 当前使用的备份索引 (0 or 1)
        
        if not CHROMA_AVAILABLE:
            print("⚠ ChromaDB 未安装，向量缓存功能禁用")
            return
        
        try:
            # 尝试加载数据库，如果损坏则从备份恢复
            if not self._try_load_or_recover():
                print("✗ 无法加载或恢复数据库")
                return
            
            self.enabled = True
            print(f"✓ 向量数据库已初始化: {db_path}")
            
        except Exception as e:
            print(f"✗ 向量数据库初始化失败: {e}")
            import traceback
            traceback.print_exc()
    
    def _try_load_or_recover(self) -> bool:
        """
        尝试加载数据库，如果损坏则从备份恢复
        
        Returns:
            bool: 是否成功加载
        """
        import shutil
        from pathlib import Path
        
        # 尝试1: 直接加载主数据库
        try:
            self._load_database(self.db_path)
            print(f"✓ 主数据库加载成功")
            return True
        except Exception as e:
            print(f"⚠ 主数据库损坏: {str(e)[:100]}")
        
        # 尝试2: 从备份恢复
        for i, backup_path in enumerate(self.backup_paths):
            if Path(backup_path).exists():
                try:
                    print(f"  尝试从备份 {i+1} 恢复...")
                    
                    # 删除损坏的主数据库
                    if Path(self.db_path).exists():
                        shutil.rmtree(self.db_path)
                    
                    # 复制备份到主数据库
                    shutil.copytree(backup_path, self.db_path)
                    print(f"  ✓ 从备份 {i+1} 恢复成功")
                    
                    # 尝试加载恢复后的数据库
                    self._load_database(self.db_path)
                    print(f"✓ 恢复后的数据库加载成功")
                    return True
                    
                except Exception as e:
                    print(f"  ✗ 备份 {i+1} 也损坏: {str(e)[:80]}")
                    continue
        
        # 尝试3: 创建新数据库
        print("⚠ 所有数据库都损坏，创建新数据库")
        try:
            if Path(self.db_path).exists():
                shutil.rmtree(self.db_path)
            self._load_database(self.db_path, create_new=True)
            print("✓ 新数据库创建成功")
            return True
        except Exception as e:
            print(f"✗ 创建新数据库失败: {e}")
            return False
    
    def _load_database(self, db_path: str, create_new: bool = False):
        """
        加载数据库
        
        Args:
            db_path: 数据库路径
            create_new: 是否创建新数据库
        """
        # 创建持久化客户端
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            )
        )
        
        if create_new:
            # 创建新集合
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        else:
            # 获取现有集合
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
    
    def get_feature(self, image_hash: str) -> Optional[np.ndarray]:
        """根据图片哈希获取特征向量"""
        if not self.enabled or not self.collection:
            return None
        
        try:
            result = self.collection.get(
                ids=[image_hash],
                include=['embeddings']
            )
            
            # 调试：打印原始结果
            # print(f"DEBUG get_feature('{image_hash[:16]}...'): ids={result.get('ids')}, embeddings_type={type(result.get('embeddings'))}")
            
            # 修复：正确判断 embeddings 是否存在且非空
            if not isinstance(result, dict):
                return None
            
            embeddings = result.get('embeddings')
            if embeddings is None:
                return None
            
            # ChromaDB 可能返回 list 或 numpy.ndarray
            # 如果是 numpy.ndarray，检查形状
            if isinstance(embeddings, np.ndarray):
                if embeddings.size == 0:
                    return None
                # 如果是二维数组，取第一行
                if embeddings.ndim == 2:
                    return embeddings[0].astype(np.float32)
                elif embeddings.ndim == 1:
                    return embeddings.astype(np.float32)
                else:
                    return None
            
            # 如果是列表，检查是否为空
            if not isinstance(embeddings, list) or len(embeddings) == 0:
                return None
            
            # 检查第一个元素是否存在
            if embeddings[0] is None:
                return None
            
            # 转换为 numpy 数组
            feature = np.array(embeddings[0], dtype=np.float32)
            return feature
            
        except Exception as e:
            error_msg = str(e)
            
            # 检测是否是数据库损坏错误
            if 'Error executing plan' in error_msg or 'Error getting embedding' in error_msg:
                print(f"\n⚠ 检测到数据库损坏，尝试从备份恢复...")
                if self._try_load_or_recover():
                    print("✓ 恢复成功，重试查询...")
                    # 重试查询
                    return self.get_feature(image_hash)
                else:
                    print("✗ 恢复失败")
            
            # print(f"⚠ 查询向量数据库失败: {e}")
            return None
    
    def store_feature(self, image_hash: str, feature: np.ndarray, flush: bool = False):
        """
        存储特征向量到数据库（使用缓冲批量写入）
        
        Args:
            image_hash: 图片哈希
            feature: 特征向量
            flush: 是否立即刷新缓冲区
        """
        if not self.enabled or not self.collection:
            return
        
        try:
            # 添加到缓冲区
            self.write_buffer.append({
                'id': image_hash,
                'embedding': feature.tolist()
            })
            
            # 如果缓冲区满了或强制刷新，则写入
            if flush or len(self.write_buffer) >= self.buffer_size:
                self._flush_buffer()
                
        except Exception as e:
            print(f"⚠ 缓冲向量失败: {e}")
    
    def _flush_buffer(self):
        """刷新缓冲区，批量写入数据库"""
        if not self.write_buffer:
            return
        
        try:
            # 提取 IDs 和 embeddings
            ids = [item['id'] for item in self.write_buffer]
            embeddings = [item['embedding'] for item in self.write_buffer]
            
            # 批量 upsert
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings
            )
            
            # 清空缓冲区
            count = len(self.write_buffer)
            self.write_buffer.clear()
            
            # 写入成功后创建备份
            self._create_backup()
            
            # 调试信息（可选）
            # print(f"✓ 批量写入 {count} 条记录")
            
        except Exception as e:
            print(f"⚠ 批量写入失败: {e}")
            # 不清空缓冲区，下次重试
    
    def _create_backup(self):
        """创建数据库备份（轮询保留2份）"""
        import shutil
        from pathlib import Path
        
        try:
            # 切换到下一个备份索引
            self.current_backup = (self.current_backup + 1) % 2
            backup_path = self.backup_paths[self.current_backup]
            
            # 删除旧备份
            if Path(backup_path).exists():
                shutil.rmtree(backup_path)
            
            # 复制当前数据库到备份
            shutil.copytree(self.db_path, backup_path)
            
            # 调试信息
            # print(f"✓ 备份 {self.current_backup + 1} 创建成功")
            
        except Exception as e:
            print(f"⚠ 创建备份失败: {e}")
    
    def flush_all(self):
        """刷新所有缓冲数据（程序退出前调用）"""
        if self.write_buffer:
            print(f"  正在刷新 {len(self.write_buffer)} 条缓冲记录...")
            self._flush_buffer()
            print(f"  ✓ 所有数据已保存")
    
    def search_similar(self, feature: np.ndarray, top_k: int = 5) -> List[Dict]:
        """搜索相似的特征向量"""
        if not self.enabled or not self.collection:
            return []
        
        try:
            results = self.collection.query(
                query_embeddings=[feature.tolist()],
                n_results=top_k,
                include=['distances', 'metadatas']
            )
            
            similar_items = []
            
            # 调试信息
            # print(f"DEBUG search_similar: results type={type(results)}")
            # if isinstance(results, dict):
            #     print(f"DEBUG keys: {results.keys()}")
            #     for key in results.keys():
            #         val = results[key]
            #         if isinstance(val, list):
            #             print(f"DEBUG {key}: len={len(val)}, type={[type(v) for v in val[:2]]}")
            
            # 修复：正确判断 results 是否存在且包含有效数据
            if not isinstance(results, dict):
                return []
            
            ids_list = results.get('ids')
            if not ids_list or not isinstance(ids_list, list) or len(ids_list) == 0:
                return []
            
            first_ids = ids_list[0]
            if not isinstance(first_ids, list) or len(first_ids) == 0:
                return []
            
            distances_list = results.get('distances', [])
            
            for i, img_id in enumerate(first_ids):
                distance = None
                if (isinstance(distances_list, list) and 
                    len(distances_list) > 0 and 
                    isinstance(distances_list[0], list) and
                    i < len(distances_list[0])):
                    try:
                        distance = float(distances_list[0][i])
                    except (TypeError, ValueError):
                        distance = None
                
                similar_items.append({
                    'image_hash': img_id,
                    'distance': distance
                })
            
            return similar_items
            
        except Exception as e:
            import traceback
            print(f"⚠ 搜索相似向量失败: {e}")
            # print(traceback.format_exc())  # 取消注释以查看详细堆栈
            return []


# ============================================================================
# 图像预处理函数
# ============================================================================

def fill_transparent(image: Image.Image, color='WHITE') -> Image.Image:
    """将透明背景转为白色"""
    image = image.convert('RGBA')
    new_image = Image.new('RGBA', image.size, color)
    new_image.paste(image, mask=image)
    image = new_image.convert('RGB')
    return image


def make_square(img: np.ndarray, target_size: int) -> np.ndarray:
    """使图像变为正方形，用白色边框填充"""
    old_size = img.shape[:2]
    desired_size = max(old_size)
    desired_size = max(desired_size, target_size)

    delta_w = desired_size - old_size[1]
    delta_h = desired_size - old_size[0]

    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    color = [255, 255, 255]
    new_im = cv2.copyMakeBorder(
        img, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )
    return new_im


def smart_resize(img: np.ndarray, size: int) -> np.ndarray:
    """智能缩放图像"""
    if img.shape[0] > size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    elif img.shape[0] < size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return img


def preprocess_image(image: Image.Image, model_input_shape: Tuple) -> np.ndarray:
    """完整的图像预处理流程"""
    _, height, _, _ = model_input_shape

    # 1. 透明背景转白色
    image = fill_transparent(image)

    # 2. PIL转numpy数组
    image = np.asarray(image)

    # 3. RGB转BGR
    image = image[:, :, ::-1]

    # 4. 制作正方形（白色边框）
    image = make_square(image, height)

    # 5. 智能缩放到目标尺寸
    image = smart_resize(image, height)

    # 6. 类型转换为float32
    image = image.astype(np.float32)

    # 7. 添加批次维度
    image = np.expand_dims(image, axis=0)

    return image


def compute_image_hash(image: Image.Image) -> str:
    """计算图像的SHA256哈希值"""
    # 将图像转换为字节
    img_bytes = image.tobytes()
    return hashlib.sha256(img_bytes).hexdigest()


# ============================================================================
# ONNX推理引擎（分割模型版本）
# ============================================================================

class SplitONNXInterrogator:
    """基于分割模型的ONNX推理引擎"""

    def __init__(self, model_name: str, model_dir: str = None):
        """初始化推理引擎"""
        self.model_name = model_name
        self.model_dir = model_dir or Config.MODEL_DIR
        self.feature_extractor_path = None
        self.classifier_path = None
        self.tags_path = None
        
        self.feature_extractor = None
        self.classifier = None
        self.tags_df = None
        
        self.feature_input_name = None
        self.feature_output_name = None
        self.classifier_input_name = None
        self.classifier_output_name = None
        self.input_shape = None
        
        # 分类头插件相关
        self.plugin_weights = {}  # {tag_name: {'weight': np.ndarray, 'bias': np.ndarray}}
        self.plugin_tags = []  # 插件标签列表

        # 查找模型文件
        self._find_model_files()

        # 延迟加载模型
        self._load_called = False

    def _find_model_files(self):
        """查找分割后的模型文件和标签文件"""
        model_dir = Path(self.model_dir) / self.model_name

        if not model_dir.exists():
            raise ValueError(f"模型目录不存在: {model_dir}")

        # 查找特征提取模型
        feature_model_path = model_dir / 'feature_extractor.onnx'
        if not feature_model_path.exists():
            raise ValueError(f"未找到特征提取模型: {feature_model_path}")
        self.feature_extractor_path = str(feature_model_path)

        # 查找分类模型
        classifier_model_path = model_dir / 'classifier.onnx'
        if not classifier_model_path.exists():
            raise ValueError(f"未找到分类模型: {classifier_model_path}")
        self.classifier_path = str(classifier_model_path)

        # 查找.csv标签文件
        csv_files = list(model_dir.glob('*.csv'))
        if not csv_files:
            raise ValueError(f"未找到.csv标签文件: {model_dir}")

        selected_tags = [f for f in csv_files if 'selected' in f.name.lower()]
        self.tags_path = str(selected_tags[0]) if selected_tags else str(csv_files[0])

        print(f"找到特征提取模型: {self.feature_extractor_path}")
        print(f"找到分类模型: {self.classifier_path}")
        print(f"找到标签文件: {self.tags_path}")
    
    def _load_plugin_weights(self):
        """加载分类头插件权重（.npy文件）"""
        plugins_dir = Path(self.model_dir) / self.model_name / 'plugins'
        
        if not plugins_dir.exists():
            print(f"插件目录不存在: {plugins_dir}，跳过插件加载")
            return
        
        npy_files = list(plugins_dir.glob('*.npy'))
        if not npy_files:
            print(f"未找到插件权重文件: {plugins_dir}")
            return
        
        print(f"\n加载分类头插件...")
        for npy_file in npy_files:
            try:
                # 从文件名提取标签名（去掉.npy后缀）
                tag_name = npy_file.stem
                
                # 加载权重数据
                weights_data = np.load(npy_file, allow_pickle=True)
                
                # 处理0维数组的情况
                if weights_data.ndim == 0:
                    weights_data = weights_data.item()
                
                # 验证数据结构
                if 'weight' not in weights_data or 'bias' not in weights_data:
                    print(f"  ⚠ 跳过 {tag_name}: 缺少weight或bias字段")
                    continue
                
                weight = weights_data['weight']  # (1, 1024)
                bias = weights_data['bias']      # (1,)
                
                # 存储到字典
                self.plugin_weights[tag_name] = {
                    'weight': weight,
                    'bias': bias
                }
                self.plugin_tags.append(tag_name)
                
                print(f"  ✓ 加载插件: {tag_name} (weight shape: {weight.shape})")
                
            except Exception as e:
                print(f"  ✗ 加载插件失败 {npy_file.name}: {e}")
        
        if self.plugin_tags:
            print(f"✓ 共加载 {len(self.plugin_tags)} 个插件分类器\n")
        else:
            print("未加载任何插件分类器\n")

    def load(self):
        """加载模型和标签"""
        if self._load_called:
            return

        # 1. 加载标签文件
        self.tags_df = pd.read_csv(self.tags_path)
        print(f"加载了 {len(self.tags_df)} 个标签")

        # 2. 配置ONNX Runtime会话选项
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        # 3. 配置执行提供者
        provider_options = []
                
        for provider in Config.EXECUTION_PROVIDERS:
            if provider == 'CUDAExecutionProvider':
                provider_options.append(
                    (provider, {
                        'device_id': Config.DEVICE_ID,
                        'gpu_mem_limit': Config.GPU_MEM_LIMIT,
                        'cudnn_conv_algo_search': 'EXHAUSTIVE',
                        'do_copy_in_default_stream': True,
                    })
                )
            elif provider == 'DmlExecutionProvider':
                dml_config = {'gpu_mem_limit': Config.GPU_MEM_LIMIT}
                
                dml_visible_devices = os.environ.get('DML_VISIBLE_DEVICES')
                if dml_visible_devices:
                    print(f"检测到 DML_VISIBLE_DEVICES={dml_visible_devices}")
                else:
                    if Config.DEVICE_ID is not None and Config.DEVICE_ID >= 0:
                        dml_config['device_id'] = Config.DEVICE_ID
                
                provider_options.append((provider, dml_config))
            else:
                provider_options.append(provider)
        
        # 4. 加载特征提取模型
        print("加载特征提取模型...")
        self.feature_extractor = ort.InferenceSession(
            self.feature_extractor_path,
            options=so,
            providers=provider_options
        )
        
        self.feature_input_name = self.feature_extractor.get_inputs()[0].name
        self.feature_output_name = self.feature_extractor.get_outputs()[0].name
        self.input_shape = self.feature_extractor.get_inputs()[0].shape
        
        print(f"特征提取模型输入: {self.feature_input_name}, 形状: {self.input_shape}")
        print(f"特征提取模型输出: {self.feature_output_name}")

        # 5. 加载分类模型
        print("加载分类模型...")
        self.classifier = ort.InferenceSession(
            self.classifier_path,
            options=so,
            providers=provider_options
        )
        
        self.classifier_input_name = self.classifier.get_inputs()[0].name
        self.classifier_output_name = self.classifier.get_outputs()[0].name
        
        print(f"分类模型输入: {self.classifier_input_name}")
        print(f"分类模型输出: {self.classifier_output_name}")
        
        # 6. 加载插件权重
        self._load_plugin_weights()

        # 7. 预热模型
        self._warmup()

        self._load_called = True
        print(f"分割模型加载完成: {self.model_name}")

    def _warmup(self):
        """预热模型"""
        try:
            batch = self.input_shape[0] if isinstance(self.input_shape[0], int) else 1
            height = self.input_shape[1] if isinstance(self.input_shape[1], int) else 448
            width = self.input_shape[2] if isinstance(self.input_shape[2], int) else 448
            channels = self.input_shape[3] if isinstance(self.input_shape[3], int) else 3

            dummy_input = np.zeros((batch, height, width, channels), dtype=np.float32)

            # 预热特征提取模型
            for _ in range(2):
                features = self.feature_extractor.run(
                    [self.feature_output_name],
                    {self.feature_input_name: dummy_input}
                )[0]
                
                # 预热分类模型
                self.classifier.run(
                    [self.classifier_output_name],
                    {self.classifier_input_name: features}
                )

            print("模型预热完成")
        except Exception as e:
            print(f"警告: 模型预热失败: {e}")

    def extract_features(
        self,
        image: Image.Image
    ) -> np.ndarray:
        """
        提取图像特征向量
        
        Args:
            image: PIL Image 对象
            
        Returns:
            特征向量 (1024维)
        """
        if not self._load_called:
            self.load()
        
        # 预处理图像
        processed_image = preprocess_image(image, self.input_shape)
        
        # 运行特征提取
        features = self.feature_extractor.run(
            [self.feature_output_name],
            {self.feature_input_name: processed_image}
        )[0]
        
        return features[0]  # 返回单个特征向量

    def classify_features(
        self,
        features: np.ndarray,
        threshold: float = 0.0
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        """
        对特征向量进行分类（包含插件分类器）
        
        Args:
            features: 特征向量 (1024维)
            threshold: 标签阈值
            
        Returns:
            (ratings, characters, tags) 三个字典的元组
        """
        if not self._load_called:
            self.load()
        
        # 确保是2D数组
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # 运行主分类器
        confidences = self.classifier.run(
            [self.classifier_output_name],
            {self.classifier_input_name: features.astype(np.float32)}
        )[0]
        
        # 解析主分类器输出
        ratings, characters, tags = self._parse_output(confidences[0], threshold)
        
        # 运行插件分类器（如果有）
        if self.plugin_weights:
            plugin_characters = self._run_plugin_classifiers(features[0], threshold)
            # 合并插件结果到characters
            characters.update(plugin_characters)
        
        return ratings, characters, tags
    
    def _run_plugin_classifiers(
        self,
        feature_vector: np.ndarray,
        threshold: float = 0.0
    ) -> Dict[str, float]:
        """
        运行插件分类器
        
        Args:
            feature_vector: 特征向量 (1024维)
            threshold: 置信度阈值
            
        Returns:
            插件分类结果 {tag_name: confidence}
        """
        if not self.plugin_weights:
            return {}
        
        # L2归一化特征向量
        norm = np.linalg.norm(feature_vector)
        if norm > 0:
            feature_normalized = feature_vector / norm
        else:
            feature_normalized = feature_vector
        
        results = {}
        
        # 批量计算所有插件的置信度
        for tag_name, weights in self.plugin_weights.items():
            weight = weights['weight']  # (1, 1024)
            bias = weights['bias']      # (1,)
            
            # 线性变换: output = weight · x + bias
            # weight shape: (1, 1024), feature_normalized shape: (1024,)
            # 需要转置weight: (1024, 1) @ (1024,) -> (1,)
            output = np.dot(weight, feature_normalized) + bias  # (1,)
            
            # Sigmoid激活
            confidence = 1.0 / (1.0 + np.exp(-output[0]))
            
            # 应用阈值
            if confidence >= threshold:
                results[tag_name] = float(confidence)
        
        return results

    def interrogate(
        self,
        image: Image.Image,
        threshold: float = 0.0,
        vector_db: Optional[VectorDBManager] = None
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], np.ndarray, bool]:
        """
        对单张图像进行推理（支持向量缓存）
        
        Args:
            image: PIL Image 对象
            threshold: 标签阈值
            vector_db: 向量数据库管理器
            
        Returns:
            (ratings, characters, tags, feature_vector, cache_hit)
        """
        # 计算图像哈希
        image_hash = compute_image_hash(image)
        
        # 尝试从向量数据库获取特征
        cached_feature = None
        cache_hit = False
        
        if vector_db and vector_db.enabled:
            cached_feature = vector_db.get_feature(image_hash)
            if cached_feature is not None:
                cache_hit = True
                # print(f"✓ 缓存命中: {image_hash[:16]}...")
        
        # 如果缓存未命中，提取特征
        if cached_feature is None:
            feature_vector = self.extract_features(image)
            
            # 存储到向量数据库
            if vector_db and vector_db.enabled:
                vector_db.store_feature(image_hash, feature_vector)
        else:
            feature_vector = cached_feature
        
        # 分类
        ratings, characters, tags = self.classify_features(feature_vector, threshold)
        
        return ratings, characters, tags
    
    def interrogate_batch(
        self,
        images: List[Image.Image],
        threshold: float = 0.0,
        max_batch_size: int = 32,
        vector_db: Optional[VectorDBManager] = None
    ) -> List[Tuple[Dict[str, float], Dict[str, float], Dict[str, float], np.ndarray, bool]]:
        """
        批量图像推理（支持向量缓存和插件分类器）
        
        Args:
            images: PIL Image 对象列表
            threshold: 标签阈值
            max_batch_size: 最大批次大小
            vector_db: 向量数据库管理器
            
        Returns:
            包含 (ratings, characters, tags, feature_vector, cache_hit) 元组的列表
        """
        if not images:
            return []
        
        if not self._load_called:
            self.load()
        
        # 1. 计算所有图像的哈希
        image_hashes = [compute_image_hash(img) for img in images]
        
        # 2. 从向量数据库批量查询
        cached_features = {}
        if vector_db and vector_db.enabled:
            for img_hash in image_hashes:
                feature = vector_db.get_feature(img_hash)
                if feature is not None:
                    cached_features[img_hash] = feature
        
        # 3. 并行预处理需要提取特征的图像
        indices_to_extract = [i for i, h in enumerate(image_hashes) if h not in cached_features]
        images_to_extract = [images[i] for i in indices_to_extract]
        
        if images_to_extract:
            executor = get_preprocess_executor()
            processed_images = list(executor.map(
                lambda img: preprocess_image(img, self.input_shape),
                images_to_extract
            ))
            
            # 4. 批量提取特征
            batch_input = np.concatenate(processed_images, axis=0)
            extracted_features = self.feature_extractor.run(
                [self.feature_output_name],
                {self.feature_input_name: batch_input}
            )[0]
            
            # 存储提取的特征
            for idx, img_idx in enumerate(indices_to_extract):
                feature = extracted_features[idx]
                img_hash = image_hashes[img_idx]
                cached_features[img_hash] = feature
                
                # 存储到向量数据库
                if vector_db and vector_db.enabled:
                    vector_db.store_feature(img_hash, feature)
        
        # 5. 批量分类所有特征
        all_features = np.array([cached_features[h] for h in image_hashes])
        
        # 分批分类（防止OOM）
        total_images = len(images)
        actual_batch_size = min(max_batch_size, total_images)
        num_batches = (total_images + actual_batch_size - 1) // actual_batch_size
        
        all_confidences = []
        for batch_idx in range(num_batches):
            start_idx = batch_idx * actual_batch_size
            end_idx = min(start_idx + actual_batch_size, total_images)
            batch_features = all_features[start_idx:end_idx]
            
            batch_confidences = self.classifier.run(
                [self.classifier_output_name],
                {self.classifier_input_name: batch_features.astype(np.float32)}
            )[0]
            
            all_confidences.append(batch_confidences)
        
        all_confidences = np.concatenate(all_confidences, axis=0)
        
        # 6. 解析结果并运行插件分类器
        all_results = []
        for i in range(total_images):
            ratings, characters, tags = self._parse_output(all_confidences[i], threshold)
            
            # 运行插件分类器
            if self.plugin_weights:
                plugin_characters = self._run_plugin_classifiers(all_features[i], threshold)
                characters.update(plugin_characters)
            
            cache_hit = image_hashes[i] in cached_features and i not in indices_to_extract
            all_results.append((ratings, characters, tags))
        
        return all_results
    
    def _parse_output(
        self,
        confidences: np.ndarray,
        threshold: float = 0.0
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        """解析模型输出"""
        if confidences.ndim == 2:
            confidences = confidences[0]
    
        ratings = {}
        characters = {}
        tags = {}
    
        for idx, row in self.tags_df.iterrows():
            tag_name = row['name']
            confidence = float(confidences[idx])
    
            category = row.get('category', 0)
    
            if category == 9:
                ratings[tag_name] = confidence
            elif category == 4:
                if confidence >= threshold:
                    characters[tag_name] = confidence
            elif category == 0:
                if confidence >= threshold:
                    tags[tag_name] = confidence
    
        return ratings, characters, tags


# ============================================================================
# 全局推理引擎实例
# ============================================================================

interrogator: Optional[SplitONNXInterrogator] = None
vector_db: Optional[VectorDBManager] = None

# 图像预处理线程池
_preprocess_executor: Optional[ThreadPoolExecutor] = None


def get_preprocess_executor() -> ThreadPoolExecutor:
    """获取全局预处理线程池"""
    global _preprocess_executor
    if _preprocess_executor is None:
        cpu_count = mp.cpu_count()
        _preprocess_executor = ThreadPoolExecutor(max_workers=cpu_count)
    return _preprocess_executor


def get_interrogator() -> SplitONNXInterrogator:
    """获取全局推理引擎实例"""
    global interrogator
    if interrogator is None:
        interrogator = SplitONNXInterrogator(Config.DEFAULT_MODEL, Config.MODEL_DIR)
        interrogator.load()
    return interrogator


def get_vector_db() -> Optional[VectorDBManager]:
    """获取全局向量数据库实例"""
    global vector_db
    if vector_db is None and Config.VECTOR_DB_ENABLED:
        vector_db = VectorDBManager(
            db_path=Config.VECTOR_DB_PATH,
            collection_name=Config.VECTOR_DB_COLLECTION
        )
    return vector_db


# ============================================================================
# 辅助函数
# ============================================================================

def is_base64_image(image_str: str) -> bool:
    """检查字符串是否为有效的base64图像"""
    try:
        if not isinstance(image_str, str):
            return False

        if image_str.startswith('data:image/'):
            base64_part = image_str.split(',', 1)[1] if ',' in image_str else image_str
        else:
            base64_part = image_str

        base64.b64decode(base64_part, validate=True)
        return True
    except Exception:
        return False


def load_base64_image(image_str: str) -> Image.Image:
    """从base64字符串加载PIL Image"""
    if image_str.startswith('data:image/'):
        image_str = image_str.split(',', 1)[1] if ',' in image_str else image_str

    image_data = base64.b64decode(image_str)
    pil_image = Image.open(BytesIO(image_data))
    return pil_image


def load_image_from_request(request: Request) -> Image.Image:
    """从请求中加载图像"""
    content_type = request.headers.get('content-type', '')

    try:
        if 'application/json' in content_type:
            json_body = request.state.json_body
            image_field = json_body.get("image") if json_body else None

            if not image_field:
                raise HTTPException(status_code=400, detail="JSON中未找到image字段")

            if isinstance(image_field, str):
                if not is_base64_image(image_field):
                    raise ValueError("无效的base64图像")
                return load_base64_image(image_field)
            else:
                raise HTTPException(status_code=400, detail="image字段必须是字符串")

        else:
            form = request.state.form_data
            image_field = form.get("image") if form else None

            if not image_field:
                raise HTTPException(status_code=400, detail="未找到image字段")

            if hasattr(image_field, 'filename') and image_field.filename:
                image_content = request.state.file_content
                return Image.open(BytesIO(image_content))
            elif isinstance(image_field, (str, bytes)):
                image_str = image_field.decode('utf-8') if isinstance(image_field, bytes) else image_field
                if not is_base64_image(image_str):
                    raise ValueError("无效的base64图像")
                return load_base64_image(image_str)
            else:
                raise HTTPException(status_code=400, detail="无效的图像格式")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"无效的图像: {str(e)}")


# ============================================================================
# FastAPI应用
# ============================================================================

# 增加 multipart 表单大小限制（默认 1MB -> 50MB）
MultiPartParser.max_part_size = 50 * 1024 * 1024  # 50MB

app = FastAPI(
    title="WD14 Tagger API (Split Models + Vector DB)",
    version="2.0.0",
    description="基于分割模型和向量数据库的WD14 Tagger API"
)

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/interrogate", response_model=InterrogateResponse)
async def interrogate(request: Request, threshold: float = Form(0.0)):
    """
    图像推理端点（支持特征向量缓存）
    
    返回包含特征向量和缓存命中状态
    """
    content_type = request.headers.get('content-type', '')

    if 'application/json' in content_type:
        try:
            json_body = await request.json()
            request.state.json_body = json_body
            if "threshold" in json_body:
                threshold = float(json_body["threshold"])
        except Exception:
            pass
    elif 'multipart/form-data' in content_type:
        form = await request.form()
        request.state.form_data = form

        image_field = form.get("image")
        if image_field and hasattr(image_field, 'filename') and image_field.filename:
            request.state.file_content = await image_field.read()
    else:
        form = await request.form()
        request.state.form_data = form

    # 加载图像
    pil_image = load_image_from_request(request)

    # 获取推理引擎和向量数据库
    engine = get_interrogator()
    db = get_vector_db()

    # 执行推理
    ratings, characters, tags = engine.interrogate(
        pil_image, threshold
    )

    # 返回结果
    return InterrogateResponse(
        ratings=ratings,
        characters=characters,
        tags=tags,
    )


@app.get("/", response_class=HTMLResponse)
async def root():
    """根端点，返回前端页面"""
    try:
        frontend_path = Path(__file__).parent / 'index.html'
        if frontend_path.exists():
            with open(frontend_path, 'r', encoding='utf-8') as f:
                return HTMLResponse(content=f.read())
        else:
            return HTMLResponse(content="<h1>前端页面未找到</h1>")
    except Exception as e:
        return HTMLResponse(content=f"<h1>加载失败: {e}</h1>")


@app.get("/health")
async def health_check():
    """健康检查端点"""
    db = get_vector_db()
    return {
        "status": "healthy",
        "model_loaded": interrogator is not None and interrogator._load_called,
        "model_name": Config.DEFAULT_MODEL,
        "use_split_models": Config.USE_SPLIT_MODELS,
        "vector_db_enabled": db.enabled if (db and db.enabled) else False,
        "vector_db_records": db.collection.count() if (db and db.enabled and db.collection) else 0
    }


@app.get("/features/{image_hash}")
async def get_feature(image_hash: str):
    """获取指定图片哈希的特征向量"""
    db = get_vector_db()
    if not db or not db.enabled:
        raise HTTPException(status_code=503, detail="向量数据库未启用")
    
    feature = db.get_feature(image_hash)
    if feature is None:
        raise HTTPException(status_code=404, detail="未找到该图片的特征向量")
    
    return {
        "image_hash": image_hash,
        "feature_vector": feature.tolist(),
        "dimension": len(feature)
    }


@app.delete("/features/{image_hash}")
async def delete_feature(image_hash: str):
    """删除指定图片哈希的特征向量"""
    db = get_vector_db()
    if not db or not db.enabled:
        raise HTTPException(status_code=503, detail="向量数据库未启用")
    
    try:
        db.collection.delete(ids=[image_hash])
        return {"status": "deleted", "image_hash": image_hash}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除失败: {str(e)}")


@app.get("/features/search")
async def search_similar_features(
    image_hash: str = None,
    top_k: int = 5
):
    """
    搜索相似的特征向量
    
    参数:
        image_hash: 图片的SHA256哈希值（可选）
                   - 如果提供，从数据库获取该图片的特征向量进行搜索
                   - 如果不提供，需要先通过 /interrogate 获取特征向量
        top_k: 返回的相似图片数量（默认5）
    
    返回:
        {
            "query_hash": "xxx",  # 查询的图片哈希
            "query_dimension": 1024,
            "results": [
                {"image_hash": "yyy", "distance": 0.05},
                ...
            ]
        }
    """
    db = get_vector_db()
    if not db or not db.enabled:
        raise HTTPException(status_code=503, detail="向量数据库未启用")
    
    if not image_hash:
        raise HTTPException(
            status_code=400, 
            detail="缺少 image_hash 参数。请先上传图片获取哈希，或直接使用 POST /interrogate 获取特征向量"
        )
    
    try:
        # 从数据库获取查询图片的特征向量
        query_feature = db.get_feature(image_hash)
        
        if query_feature is None:
            raise HTTPException(
                status_code=404,
                detail=f"未找到哈希为 {image_hash[:16]}... 的图片特征向量。请先上传该图片进行推理。"
            )
        
        # 验证维度
        if len(query_feature) != 1024:
            raise ValueError(f"特征向量维度错误: 期望1024, 实际{len(query_feature)}")
        
        # 搜索相似向量
        similar = db.search_similar(query_feature, top_k)
        
        return {
            "query_hash": image_hash,
            "query_dimension": len(query_feature),
            "results": similar
        }
        
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        print(f"搜索失败: {e}")
        # print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"搜索失败: {str(e)}")


@app.post("/features/search")
async def search_similar_by_image(
    request: Request
):
    """
    通过上传图片搜索相似图片
    
    流程:
        1. 接收上传的图片
        2. 提取特征向量
        3. 在数据库中搜索相似图片
        4. 返回结果（不包含上传的图片本身）
    
    支持格式:
        - Form Data: image=base64_string&top_k=5
        - 文件上传: image=@file.jpg (top_k从查询参数获取)
    """
    db = get_vector_db()
    if not db or not db.enabled:
        raise HTTPException(status_code=503, detail="向量数据库未启用")
    
    try:
        # 解析 top_k 参数
        top_k = 5
        if 'top_k' in request.query_params:
            try:
                top_k = int(request.query_params['top_k'])
            except ValueError:
                pass
        
        # 加载图像
        pil_image = None
        content_type = request.headers.get('content-type', '')
        
        if 'multipart/form-data' in content_type:
            form = await request.form()
            image_field = form.get("image")
            
            # 从表单中获取 top_k
            if 'top_k' in form:
                try:
                    top_k = int(form['top_k'])
                except (ValueError, TypeError):
                    pass
            
            if image_field:
                if isinstance(image_field, str):
                    # Base64 字符串
                    if not is_base64_image(image_field):
                        raise ValueError("无效的base64图像")
                    pil_image = load_base64_image(image_field)
                elif hasattr(image_field, 'filename') and image_field.filename:
                    # 文件对象
                    image_content = await image_field.read()
                    pil_image = Image.open(BytesIO(image_content))
        
        if pil_image is None:
            raise HTTPException(
                status_code=400, 
                detail="未找到有效的图片数据。请使用 multipart/form-data 格式上传，字段名为 'image'"
            )
        
        # 计算图片哈希
        image_hash = compute_image_hash(pil_image)
        
        # 获取推理引擎
        engine = get_interrogator()
        
        # 提取特征向量（不存储到数据库，仅用于搜索）
        feature_vector = engine.extract_features(pil_image)
        
        # 验证维度
        if len(feature_vector) != 1024:
            raise ValueError(f"特征向量维度错误: 期望1024, 实际{len(feature_vector)}")
        
        # 搜索相似向量
        similar = db.search_similar(feature_vector, top_k)
        
        # 过滤掉查询图片本身（如果存在）
        filtered_results = [item for item in similar if item['image_hash'] != image_hash]
        
        return {
            "query_hash": image_hash,
            "query_dimension": len(feature_vector),
            "total_found": len(filtered_results),
            "results": filtered_results
        }
        
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        print(f"搜索失败: {e}")
        # print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"搜索失败: {str(e)}")


@app.post("/interrogate_batch", response_model=BatchInterrogateResponse)
async def interrogate_batch(request: Request):
    """
    批量图像推理端点（支持特征向量缓存）
    """
    import time
    start_time = time.time()

    try:
        json_body = await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"无效的 JSON: {str(e)}")

    images_data = json_body.get("images")
    if not images_data or not isinstance(images_data, list):
        raise HTTPException(status_code=400, detail="images 字段必须是字符串列表")

    threshold = float(json_body.get("threshold", 0.0))

    MAX_IMAGES = 256
    if len(images_data) > MAX_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"单次请求最多支持{MAX_IMAGES}张图像，请使用多个请求"
        )

    # 加载所有图像
    pil_images = []
    for i, image_str in enumerate(images_data):
        try:
            if not is_base64_image(image_str):
                raise ValueError("无效的 base64 图像")
            pil_image = load_base64_image(image_str)
            pil_images.append(pil_image)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"第{i}张图像加载失败：{str(e)}"
            )

    # 获取推理引擎和向量数据库
    engine = get_interrogator()
    db = get_vector_db()

    # 执行批量推理
    total_images = len(pil_images)
    if total_images <= 8:
        batch_size = 8
    elif total_images <= 16:
        batch_size = 16
    elif total_images <= 32:
        batch_size = 32
    else:
        batch_size = 32

    all_results = engine.interrogate_batch(
        pil_images,
        threshold=threshold,
        max_batch_size=batch_size,
        vector_db=db
    )

    # 构建响应
    results = []
    cache_hits = sum(1 for _, _, _, _, hit in all_results if hit)
    
    for ratings, characters, tags, feature_vector, cache_hit in all_results:
        results.append(
            BatchImageResponse(
                ratings=ratings,
                characters=characters,
                tags=tags,
                feature_vector=feature_vector.tolist(),
                cache_hit=cache_hit
            )
        )

    actual_batches = (total_images + batch_size - 1) // batch_size

    elapsed = time.time() - start_time
    print(f"批量推理完成：{total_images}张图像，{actual_batches}个批次，"
          f"缓存命中: {cache_hits}/{total_images}，耗时{elapsed:.3f}秒")

    return BatchInterrogateResponse(
        results=results,
        total=total_images,
        batches=actual_batches
    )


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="WD14 Tagger API (Split Models + Vector DB)")
    parser.add_argument("--host", type=str, default=None,
                        help=f"服务器地址 (默认从配置文件读取)")
    parser.add_argument("--port", type=int, default=None,
                        help=f"服务器端口 (默认从配置文件读取)")
    parser.add_argument("--model-dir", type=str, default=None,
                        help=f"模型目录 (默认从配置文件读取)")
    parser.add_argument("--model", type=str, default=None,
                        help=f"模型名称 (默认从配置文件读取)")
    parser.add_argument("--config", type=str, default=None,
                        help=f"配置文件路径 (默认：./config.json)")
    parser.add_argument("--reload", action="store_true", default=False,
                        help="启用自动重载（仅开发模式）")
    parser.add_argument("--no-vector-db", action="store_true", default=False,
                        help="禁用向量数据库")
    
    args = parser.parse_args()
    
    # 首先从配置文件加载配置
    Config.load_from_file(args.config)
    
    # 命令行参数覆盖配置文件和环境变量（只有当用户显式指定时才覆盖）
    if args.model_dir is not None:
        Config.MODEL_DIR = args.model_dir
    if args.model is not None:
        Config.DEFAULT_MODEL = args.model
    if args.host is not None:
        Config.HOST = args.host
    if args.port is not None:
        Config.PORT = args.port
    
    if args.no_vector_db:
        Config.VECTOR_DB_ENABLED = False

    print("=" * 60)
    print("WD14 Tagger API (Split Models + Vector DB)")
    print("=" * 60)
    display_host = "localhost" if Config.HOST in ["0.0.0.0", "::"] else Config.HOST
    print(f"服务器地址：http://{display_host}:{Config.PORT}")
    print(f"API文档：http://{display_host}:{Config.PORT}/docs")
    print(f"使用分割模型: {Config.USE_SPLIT_MODELS}")
    print(f"向量数据库: {'启用' if Config.VECTOR_DB_ENABLED else '禁用'}")
    
    if Config.VECTOR_DB_ENABLED:
        print(f"  数据库路径: {Config.VECTOR_DB_PATH}")
        print(f"  集合名称: {Config.VECTOR_DB_COLLECTION}")
    
    # 显示执行提供者信息
    try:
        import onnxruntime as ort
        available_providers = ort.get_available_providers()
        
        if Config.EXECUTION_PROVIDERS:
            if 'CUDAExecutionProvider' in Config.EXECUTION_PROVIDERS:
                print(f"设备 ID: {Config.DEVICE_ID} (CUDA)")
            elif 'DmlExecutionProvider' in Config.EXECUTION_PROVIDERS:
                dml_device = Config.get_dml_device_info()
                if dml_device:
                    print(f"使用设备 ID: {dml_device.get('device_id', 'N/A')} ({dml_device.get('note', '')})")
            else:
                print(f"⚠ 仅使用 CPU (无 GPU 加速)")
    except Exception as e:
        print(f"注意：无法检查提供者信息：{e}")
    
    print("=" * 60)

    # 预加载模型
    try:
        get_interrogator()
        print("模型预加载完成")
    except Exception as e:
        print(f"警告: 模型预加载失败: {e}")

    # 初始化向量数据库
    if Config.VECTOR_DB_ENABLED:
        try:
            db = get_vector_db()
            if db and db.enabled:
                print("向量数据库初始化完成")
        except Exception as e:
            print(f"警告: 向量数据库初始化失败: {e}")

    print("\n启动服务器...")
    print(f"访问 http://{args.host}:{args.port}/docs 查看API文档\n")

    uvicorn.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        reload=args.reload
    )


if __name__ == "__main__":
    main()
