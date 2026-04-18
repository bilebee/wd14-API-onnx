"""
WD14 Tagger API - 极简ONNX实现
单文件版本，仅包含核心ONNX推理功能
"""

import os
import sys
import base64
import json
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
from pydantic import BaseModel
import uvicorn


# ============================================================================
# 配置
# ============================================================================

class Config:
    """全局配置"""
    # 模型路径配置
    MODEL_DIR = './model'
    DEFAULT_MODEL = 'vit'

    # 服务器配置
    HOST = '0.0.0.0'
    PORT = 8087

    # 推理配置
    GPU_MEM_LIMIT = 2 * 1024 * 1024 * 1024  # 2GB
    EXECUTION_PROVIDERS = []  # 将在下面自动检测
    DEVICE_ID = 0  # DirectML/CUDA 设备 ID
    
    # 配置文件路径
    CONFIG_FILE = None
    
    @classmethod
    def get_dml_device_info(cls) -> dict:
        """获取 DirectML 设备信息（仅用于显示，不创建会话）
        
        注意：此方法依赖于 DML_VISIBLE_DEVICES 环境变量的设置。
        
        Returns:
            设备信息字典，包含 device_id 等字段，失败返回空字典
        """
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
            # 默认查找当前目录下的 config.json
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
            
            # DML_VISIBLE_DEVICES 环境变量优先（Microsoft 官方推荐方式）
            dml_visible_devices = os.environ.get('DML_VISIBLE_DEVICES')
            if dml_visible_devices:
                # print(f"检测到 DML_VISIBLE_DEVICES 环境变量：{dml_visible_devices}")
                # 如果设置了 DML_VISIBLE_DEVICES，使用第一个指定的设备 ID
                try:
                    device_ids = [int(x.strip()) for x in dml_visible_devices.split(',') if x.strip() and x.strip() != '-1']
                    if device_ids:
                        cls.DEVICE_ID = device_ids[0]
                        # print(f"将使用设备 ID: {cls.DEVICE_ID} (来自 DML_VISIBLE_DEVICES)")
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


class BatchInterrogateRequest(BaseModel):
    """批量推理请求模型"""
    images: List[str]  # base64 图像列表
    threshold: float = 0.0


class BatchImageResponse(BaseModel):
    """单张图像的批量响应"""
    ratings: Dict[str, float]
    characters: Dict[str, float]
    tags: Dict[str, float]


class BatchInterrogateResponse(BaseModel):
    """批量推理响应模型"""
    results: List[BatchImageResponse]
    total: int
    batches: int


# ============================================================================
# 图像预处理函数
# ============================================================================

def fill_transparent(image: Image.Image, color='WHITE') -> Image.Image:
    """
    将透明背景转为白色
    处理PNG的alpha通道
    """
    image = image.convert('RGBA')
    new_image = Image.new('RGBA', image.size, color)
    new_image.paste(image, mask=image)
    image = new_image.convert('RGB')
    return image


def make_square(img: np.ndarray, target_size: int) -> np.ndarray:
    """
    使图像变为正方形，用白色边框填充
    """
    old_size = img.shape[:2]  # (height, width)
    desired_size = max(old_size)
    desired_size = max(desired_size, target_size)

    # 计算需要填充的像素
    delta_w = desired_size - old_size[1]
    delta_h = desired_size - old_size[0]

    # 计算上下左右边框
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    # 白色边框填充
    color = [255, 255, 255]
    new_im = cv2.copyMakeBorder(
        img, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )
    return new_im


def smart_resize(img: np.ndarray, size: int) -> np.ndarray:
    """
    智能缩放图像
    缩小使用INTER_AREA，放大使用INTER_CUBIC
    """
    if img.shape[0] > size:
        # 缩小: 使用INTER_AREA（最适合缩小）
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    elif img.shape[0] < size:
        # 放大: 使用INTER_CUBIC（三次插值）
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return img


def preprocess_image(image: Image.Image, model_input_shape: Tuple) -> np.ndarray:
    """
    完整的图像预处理流程

    Args:
        image: PIL Image对象
        model_input_shape: 模型输入形状 (batch, height, width, channels)

    Returns:
        预处理后的numpy数组，形状为 (1, height, width, 3)
    """
    # 获取目标尺寸
    _, height, _, _ = model_input_shape

    # 1. 透明背景转白色
    image = fill_transparent(image)

    # 2. PIL转numpy数组
    image = np.asarray(image)

    # 3. RGB转BGR (PIL使用RGB，OpenCV使用BGR)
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


# ============================================================================
# ONNX推理引擎
# ============================================================================

class ONNXInterrogator:
    """ONNX模型推理引擎"""

    def __init__(self, model_name: str, model_dir: str = None):
        """
        初始化推理引擎

        Args:
            model_name: 模型名称（目录名）
            model_dir: 模型根目录
        """
        self.model_name = model_name
        self.model_dir = model_dir or Config.MODEL_DIR
        self.model_path = None
        self.tags_path = None
        self.model = None
        self.tags_df = None
        self.input_name = None
        self.output_name = None
        self.input_shape = None

        # 查找模型文件
        self._find_model_files()

        # 延迟加载模型
        self._load_called = False

    def _find_model_files(self):
        """查找模型和标签文件"""
        model_dir = Path(self.model_dir) / self.model_name

        if not model_dir.exists():
            raise ValueError(f"模型目录不存在: {model_dir}")

        # 查找.onnx文件，优先使用 model.onnx
        onnx_files = list(model_dir.glob('*.onnx'))
        if not onnx_files:
            raise ValueError(f"未找到.onnx文件: {model_dir}")

        # 优先选择 model.onnx
        model_onnx = model_dir / 'model.onnx'
        if model_onnx.exists():
            self.model_path = str(model_onnx)
        elif len(onnx_files) == 1:
            self.model_path = str(onnx_files[0])
        else:
            # 如果有多个onnx文件且没有model.onnx，抛出错误
            raise ValueError(f"找到多个.onnx文件，请指定使用哪一个: {model_dir}\n文件列表: {[f.name for f in onnx_files]}")

        # 查找.csv标签文件
        csv_files = list(model_dir.glob('*.csv'))
        if not csv_files:
            raise ValueError(f"未找到.csv标签文件: {model_dir}")

        # 优先选择selected_tags.csv或其他csv文件
        selected_tags = [f for f in csv_files if 'selected' in f.name.lower()]
        self.tags_path = str(selected_tags[0]) if selected_tags else str(csv_files[0])

        print(f"找到模型文件: {self.model_path}")
        print(f"找到标签文件: {self.tags_path}")

    def load(self):
        """加载模型和标签"""
        if self._load_called:
            return

        # print(f"正在加载模型: {self.model_name}")

        # 1. 加载标签文件
        self.tags_df = pd.read_csv(self.tags_path)
        print(f"加载了 {len(self.tags_df)} 个标签")

        # 2. 配置ONNX Runtime会话选项
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        # 3. 配置执行提供者（根据硬件自动选择）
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
                # DML 配置
                dml_config = {
                    'gpu_mem_limit': Config.GPU_MEM_LIMIT,
                }
                
                # 检查是否设置了 DML_VISIBLE_DEVICES
                dml_visible_devices = os.environ.get('DML_VISIBLE_DEVICES')
                
                # 关键逻辑：
                # 1. 如果设置了 DML_VISIBLE_DEVICES，不传递 device_id
                #    因为 DML_VISIBLE_DEVICES 已经过滤了设备，DirectML 会自动使用唯一可见的设备
                # 2. 如果没设置环境变量，但配置文件指定了 device_id，则传递 device_id
                if dml_visible_devices:
                    # 已设置环境变量，不传递 device_id
                    print(f"检测到 DML_VISIBLE_DEVICES={dml_visible_devices}")
                    # print(f"DirectML 将自动选择设备 (不传递 device_id)")
                else:
                    # 未设置环境变量，使用配置文件中的 device_id
                    if Config.DEVICE_ID is not None and Config.DEVICE_ID >= 0:
                        dml_config['device_id'] = Config.DEVICE_ID
                        # print(f"DirectML 将使用设备 ID: {Config.DEVICE_ID} (来自配置文件)")
                
                provider_options.append(
                    (provider, dml_config)
                )
            else:
                # CPUExecutionProvider
                provider_options.append(provider)
                
        # 4. 创建推理会话
        self.model = ort.InferenceSession(
            self.model_path,
            options=so,
            providers=provider_options
        )

        # 5. 获取输入输出信息
        self.input_name = self.model.get_inputs()[0].name
        self.output_name = self.model.get_outputs()[0].name
        self.input_shape = self.model.get_inputs()[0].shape
        
        # print(f"输入形状：{self.input_shape}")
        # print(f"使用提供者：{self.model.get_providers()}")
                
        # 显示设备信息
        if 'DmlExecutionProvider' in self.model.get_providers():
            try:
                # 尝试获取更多设备信息
                provider_options = self.model.get_provider_options()
                if 'DmlExecutionProvider' in provider_options:
                    dml_options = provider_options['DmlExecutionProvider']
                    if dml_options and 'device_id' in dml_options:
                        actual_device_id = dml_options['device_id']
                        # print(f"DirectML 设备 ID: {actual_device_id}")
                        # 尝试显示设备名称
                        try:
                            import subprocess
                            result = subprocess.run(
                                ["powershell", "-Command", 
                                 f"Get-WmiObject Win32_VideoController | Select-Object -Index {actual_device_id} -ExpandProperty Name"],
                                capture_output=True,
                                text=True,
                                timeout=3
                            )
                            if result.returncode == 0 and result.stdout.strip():
                                gpu_name = result.stdout.strip()
                                # print(f"DirectML 设备名称：{gpu_name}")
                                # print(f"✓ DirectML 设备已激活：{gpu_name}")

                        except Exception:
                            ort.print_debug_info()
                            # print(f"✓ DirectML 设备已激活")
            except Exception as e:
                ort.print_debug_info()
                # print(f"注意：无法获取详细设备信息：{e}")
        elif 'CUDAExecutionProvider' in self.model.get_providers():
            try:
                provider_options = self.model.get_provider_options()
                if 'CUDAExecutionProvider' in provider_options:
                    cuda_options = provider_options['CUDAExecutionProvider']
                    # if cuda_options and 'device_id' in cuda_options:
                        # print(f"CUDA 设备 ID: {cuda_options['device_id']}")
                        # print(f"✓ CUDA 设备已激活")
            except Exception as e:
                ort.print_debug_info()
                # print(f"注意：无法获取 CUDA 设备信息：{e}")

        # 6. 预热模型
        self._warmup()

        self._load_called = True
        print(f"模型加载完成: {self.model_name}")

    def _warmup(self):
        """预热模型以减少首次推理延迟"""
        try:
            # 处理动态维度
            batch = self.input_shape[0] if isinstance(self.input_shape[0], int) else 1
            height = self.input_shape[1] if isinstance(self.input_shape[1], int) else 448
            width = self.input_shape[2] if isinstance(self.input_shape[2], int) else 448
            channels = self.input_shape[3] if isinstance(self.input_shape[3], int) else 3

            # 创建dummy输入
            dummy_input = np.zeros((batch, height, width, channels), dtype=np.float32)

            # 运行3次预热
            for _ in range(3):
                self.model.run([self.output_name], {self.input_name: dummy_input})

            # print("模型预热完成")
        except Exception as e:
            print(f"警告: 模型预热失败: {e}")

    def interrogate(
        self,
        image: Image.Image,
        threshold: float = 0.0
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        """
        对单张图像进行推理
    
        Args:
            image: PIL Image 对象
            threshold: 标签阈值
    
        Returns:
            (ratings, characters, tags) 三个字典的元组
        """
        # 确保模型已加载
        if not self._load_called:
            self.load()
    
        # 1. 预处理图像
        processed_image = preprocess_image(image, self.input_shape)
    
        # 2. 运行推理
        confidences = self.model.run([self.output_name], {self.input_name: processed_image})[0]
    
        # 3. 解析输出
        return self._parse_output(confidences, threshold)
    
    def interrogate_batch(
        self,
        images: List[Image.Image],
        threshold: float = 0.0,
        max_batch_size: int = 32
    ) -> List[Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]]:
        """
        批量图像推理 - 高吞吐优化
        并行预处理 + GPU 推理分离，解决 GPU 使用不连续问题
    
        Args:
            images: PIL Image 对象列表
            threshold: 标签阈值
            max_batch_size: 最大批次大小（防止 OOM）
    
        Returns:
            包含 (ratings, characters, tags) 元组的列表
        """
        if not images:
            return []
    
        # 确保模型已加载
        if not self._load_called:
            self.load()
    
        # 1. 并行预处理所有图像（多核 CPU 优化）
        executor = get_preprocess_executor()
        processed_images = list(executor.map(
            lambda img: preprocess_image(img, self.input_shape),
            images
        ))
    
        # 2. 自动分批处理（防止 OOM）
        total_images = len(images)
        actual_batch_size = min(max_batch_size, total_images)
        num_batches = (total_images + actual_batch_size - 1) // actual_batch_size
    
        all_results = []
    
        for batch_idx in range(num_batches):
            start_idx = batch_idx * actual_batch_size
            end_idx = min(start_idx + actual_batch_size, total_images)
            batch_images = processed_images[start_idx:end_idx]
    
            # 拼接批次
            batch_input = np.concatenate(batch_images, axis=0)
    
            # 批量推理
            batch_confidences = self.model.run(
                [self.output_name],
                {self.input_name: batch_input}
            )[0]
    
            # 解析批次结果
            for i in range(len(batch_confidences)):
                results = self._parse_output(batch_confidences[i], threshold)
                all_results.append(results)
    
        return all_results
    
    def _parse_output(
        self,
        confidences: np.ndarray,
        threshold: float = 0.0
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        """
        解析模型输出
    
        Args:
            confidences: 模型输出的置信度数组（可能是 1D 或 2D）
            threshold: 阈值
    
        Returns:
            (ratings, characters, tags) 三个字典的元组
        """
        # 处理维度：如果是 2D 数组（批量推理返回），取第一个元素
        if confidences.ndim == 2:
            confidences = confidences[0]
    
        ratings = {}
        characters = {}
        tags = {}
    
        # 遍历所有标签，先分类再过滤
        for idx, row in self.tags_df.iterrows():
            tag_name = row['name']
            confidence = float(confidences[idx])
    
            # 根据 category 列分类
            category = row.get('category', 0)
    
            if category == 9:
                # 评分（general, sensitive, questionable, explicit）- 始终返回，不过滤
                ratings[tag_name] = confidence
            elif category == 4:
                # 角色 - 应用阈值过滤
                if confidence >= threshold:
                    characters[tag_name] = confidence
            elif category == 0:
                # 通用标签 - 应用阈值过滤
                if confidence >= threshold:
                    tags[tag_name] = confidence
    
        return ratings, characters, tags


# ============================================================================
# 全局推理引擎实例
# ============================================================================

interrogator: Optional[ONNXInterrogator] = None

# 图像预处理线程池（多核并行优化）
_preprocess_executor: Optional[ThreadPoolExecutor] = None


def get_preprocess_executor() -> ThreadPoolExecutor:
    """获取全局预处理线程池"""
    global _preprocess_executor
    if _preprocess_executor is None:
        # 使用 CPU 核心数作为线程数，最大化并行效率
        cpu_count = mp.cpu_count()
        _preprocess_executor = ThreadPoolExecutor(max_workers=cpu_count)
    return _preprocess_executor


def get_interrogator() -> ONNXInterrogator:
    """获取全局推理引擎实例"""
    global interrogator
    if interrogator is None:
        interrogator = ONNXInterrogator(Config.DEFAULT_MODEL, Config.MODEL_DIR)
        interrogator.load()
    return interrogator


# ============================================================================
# 辅助函数
# ============================================================================

def is_base64_image(image_str: str) -> bool:
    """检查字符串是否为有效的base64图像"""
    try:
        if not isinstance(image_str, str):
            return False

        # 检查是否有data:image/前缀
        if image_str.startswith('data:image/'):
            base64_part = image_str.split(',', 1)[1] if ',' in image_str else image_str
        else:
            base64_part = image_str

        # 尝试解码
        base64.b64decode(base64_part, validate=True)
        return True
    except Exception:
        return False


def load_base64_image(image_str: str) -> Image.Image:
    """从base64字符串加载PIL Image"""
    # 处理data:image/前缀
    if image_str.startswith('data:image/'):
        image_str = image_str.split(',', 1)[1] if ',' in image_str else image_str

    # 解码base64
    image_data = base64.b64decode(image_str)

    # 加载PIL Image
    pil_image = Image.open(BytesIO(image_data))
    return pil_image


def load_image_from_request(request: Request) -> Image.Image:
    """
    从请求中加载图像
    支持JSON body、form data、文件上传
    """
    content_type = request.headers.get('content-type', '')

    try:
        if 'application/json' in content_type:
            # JSON格式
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
            # Form data或文件上传
            form = request.state.form_data
            image_field = form.get("image") if form else None

            if not image_field:
                raise HTTPException(status_code=400, detail="未找到image字段")

            # 检查是否为文件上传
            if hasattr(image_field, 'filename') and image_field.filename:
                # 文件上传
                image_content = request.state.file_content
                return Image.open(BytesIO(image_content))
            elif isinstance(image_field, (str, bytes)):
                # Base64字符串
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

app = FastAPI(
    title="WD14 Tagger API (Simple ONNX)",
    version="1.0.0",
    description="极简版WD14 Tagger API，仅支持ONNX推理"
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


@app.post("/interrogate", response_model=InterrogateResponse)
async def interrogate(request: Request, threshold: float = Form(0.0)):
    """
    图像推理端点

    支持的请求格式:
    1. JSON: {"image": "base64_string", "threshold": 0.5}
    2. Form Data: image=base64_string&threshold=0.5
    3. 文件上传: image=@file.jpg&threshold=0.5
    """
    # 解析请求body（用于JSON处理）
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
        # 对于form data，我们需要提前读取文件内容
        form = await request.form()
        request.state.form_data = form

        # 检查是否有文件上传
        image_field = form.get("image")
        if image_field and hasattr(image_field, 'filename') and image_field.filename:
            request.state.file_content = await image_field.read()
    else:
        form = await request.form()
        request.state.form_data = form

    # 加载图像
    pil_image = load_image_from_request(request)

    # 获取推理引擎
    engine = get_interrogator()

    # 执行推理
    ratings, characters, tags = engine.interrogate(pil_image, threshold)

    # 返回结果
    return InterrogateResponse(
        ratings=ratings,
        characters=characters,
        tags=tags
    )


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "model_loaded": interrogator is not None and interrogator._load_called,
        "model_name": Config.DEFAULT_MODEL
    }


@app.get("/usage", response_class=HTMLResponse)
async def usage_guide():
    """API 使用教程端点"""
    try:
        # 尝试读取 API_USAGE.md 文件
        with open(Path(__file__).parent / "API_USAGE.md", "r", encoding="utf-8") as f:
            content = f.read()
        
        # 简单的 Markdown 转 HTML
        html_content = content.replace("```python", '<pre style="background:#f5f5f5;padding:15px;border-radius:5px;overflow:auto;"><code class="language-python">')
        html_content = html_content.replace("```bash", '<pre style="background:#f5f5f5;padding:15px;border-radius:5px;overflow:auto;"><code class="language-bash">')
        html_content = html_content.replace("```json", '<pre style="background:#f5f5f5;padding:15px;border-radius:5px;overflow:auto;"><code class="language-json">')
        html_content = html_content.replace("```", "</code></pre>")
        html_content = html_content.replace("### ", "<h3 style='color:#667eea;margin:20px 0 10px 0;'>")
        html_content = html_content.replace("## ", "<h2 style='color:#667eea;margin:25px 0 15px 0;border-bottom:2px solid #667eea;padding-bottom:8px;'>")
        html_content = html_content.replace("\n\n", "</p><p>")
        
        return f"""
<!DOCTYPE html>
<html>
<head>
    <title>WD14 Tagger - API 使用教程</title>
    <meta charset="utf-8">
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 900px;
            margin: 30px auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }}
        .container {{
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }}
        h1 {{
            color: #333;
            text-align: center;
            margin-bottom: 10px;
        }}
        .back-link {{
            text-align: center;
            margin-bottom: 20px;
        }}
        .back-link a {{
            color: #667eea;
            text-decoration: none;
        }}
        .back-link a:hover {{
            text-decoration: underline;
        }}
        pre {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            overflow-x: auto;
            border-left: 4px solid #667eea;
        }}
        code {{
            font-family: 'Consolas', 'Monaco', monospace;
        }}
        .note {{
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 15px;
            margin: 20px 0;
        }}
        .tip {{
            background: #d1ecf1;
            border-left: 4px solid #17a2b8;
            padding: 15px;
            margin: 20px 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="back-link">
            <a href="/">← 返回 Web 界面</a>
        </div>
        {html_content}
    </div>
</body>
</html>
"""
    except Exception as e:
        return f"<html><body><h1>教程文档加载失败：{e}</h1><p><a href='/'>返回首页</a></p></body></html>"


@app.post("/interrogate_batch", response_model=BatchInterrogateResponse)
async def interrogate_batch(request: Request):
    """
    批量图像推理端点 - 高吞吐优化

    专为高吞吐量设计，支持批量处理多张图像。
    自动分批处理以防止 OOM，适合大规模批量推理任务。

    请求格式:
    {
        "images": ["base64_string1", "base64_string2", ...],
        "threshold": 0.5
    }

    响应格式:
    {
        "results": [
            {
                "ratings": {...},
                "characters": {...},
                "tags": {...}
            },
            ...
        ],
        "total": 10,
        "batches": 1
    }
    """
    import time
    start_time = time.time()

    # 解析 JSON 请求
    try:
        json_body = await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"无效的 JSON: {str(e)}")

    # 提取参数
    images_data = json_body.get("images")
    if not images_data or not isinstance(images_data, list):
        raise HTTPException(status_code=400, detail="images 字段必须是字符串列表")

    threshold = float(json_body.get("threshold", 0.0))

    # 限制最大批量大小（防止滥用）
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

    # 获取推理引擎
    engine = get_interrogator()

    # 执行批量推理（自动分批）
    # 动态批次大小：根据图像数量调整，最大化 GPU 利用率
    # 对于少量图像使用较小批次，大量图像使用较大批次
    total_images = len(pil_images)
    if total_images <= 8:
        batch_size = 8
    elif total_images <= 16:
        batch_size = 16
    elif total_images <= 32:
        batch_size = 32
    else:
        batch_size = 32  # 保守的批次大小以防 OOM

    all_results = engine.interrogate_batch(
        pil_images,
        threshold=threshold,
        max_batch_size=batch_size
    )

    # 构建响应
    results = []
    for ratings, characters, tags in all_results:
        results.append(
            BatchImageResponse(
                ratings=ratings,
                characters=characters,
                tags=tags
            )
        )

    # 计算实际批次数
    actual_batches = (total_images + batch_size - 1) // batch_size

    elapsed = time.time() - start_time
    print(f"批量推理完成：{total_images}张图像，{actual_batches}个批次，耗时{elapsed:.3f}秒")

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
    parser = argparse.ArgumentParser(description="WD14 Tagger API (Simple ONNX)")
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

    # print("=" * 60)
    # print("WD14 Tagger API (Simple ONNX)")
    # print("=" * 60)
    # if Config.CONFIG_FILE:
        # print(f"配置文件：{Config.CONFIG_FILE}")
    # print(f"模型目录：{Config.MODEL_DIR}")
    # print(f"模型名称：{Config.DEFAULT_MODEL}")
    display_host = "localhost" if Config.HOST in ["0.0.0.0", "::"] else Config.HOST
    print(f"服务器地址：http://{display_host}:{Config.PORT}")
    print(f"API文档：http://{display_host}:{Config.PORT}/docs")
    # print(f"设备 ID: {Config.DEVICE_ID}")
    # print(f"执行提供者：{Config.EXECUTION_PROVIDERS}")
    # print("=" * 60)
    
    # 显示可用的执行提供者信息
    try:
        import onnxruntime as ort
        available_providers = ort.get_available_providers()
        # print(f"\nONNX Runtime 可用提供者：{available_providers}")
        
        # 显示当前配置的执行提供者
        if Config.EXECUTION_PROVIDERS:
            # print(f"\n 已配置的提供者：{Config.EXECUTION_PROVIDERS}")
            
            # 根据提供者显示设备信息
            if 'CUDAExecutionProvider' in Config.EXECUTION_PROVIDERS:
                # print(f"CUDA 已启用 (NVIDIA GPU)")
                print(f"设备 ID: {Config.DEVICE_ID}")
            elif 'DmlExecutionProvider' in Config.EXECUTION_PROVIDERS:
                # print(f"DirectML 已启用")
                
                # 获取当前 DirectML 设备信息（仅用于显示）
                dml_device = Config.get_dml_device_info()
                if dml_device:
                    print(f"使用设备 ID: {dml_device.get('device_id', 'N/A')} ({dml_device.get('note', '')})")
            else:
                print(f"  ⚠ 仅使用 CPU (无 GPU 加速)")
        
        # print("\n 提示：执行提供者按优先级自动选择 (CUDA > DML > CPU)")
    except Exception as e:
        print(f"注意：无法检查提供者信息：{e}")
    # print("=" * 60)

    # 预加载模型
    try:
        get_interrogator()
        # print("模型预加载完成")
    except Exception as e:
        print(f"警告: 模型预加载失败: {e}")
        # print("模型将在首次请求时加载")

    # print("\n启动服务器...")
    # print(f"访问 http://{args.host}:{args.port} 查看API文档\n")

    uvicorn.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        reload=args.reload
    )


if __name__ == "__main__":
    main()
