# WD14 Tagger API

基于 ONNX Runtime 的 WD14 图像标签识别 API 服务，支持高性能的动漫图像自动打标。

## ✨ 特性

- 🚀 **高性能推理**：基于 ONNX Runtime，支持 CPU/GPU/DirectML/TensorRT 加速
- 🔌 **插件系统**：支持角色识别插件扩展（需使用拆分模型版本）
- 💾 **向量缓存**：支持 ChromaDB 特征向量缓存，避免重复计算
- 🌐 **RESTful API**：提供标准的 HTTP API 接口
- 📦 **简单易用**：单文件部署，开箱即用

## 📋 目录结构

```
wd14-API-onnx/
├── wd14_onnx_simple.py          # 核心 API 服务（标准版）
├── wd14_onnx_split.py           # 拆分模型 API 服务（支持插件扩展）
├── config.example.json          # 标准版配置示例
├── config_split.example.json    # 拆分版配置示例
├── split_model.py               # 模型拆分工具
├── model/                       # 模型文件目录
│   └── vit/
│       ├── model.onnx           # 完整模型
│       ├── feature_extractor.onnx  # 特征提取器（拆分后）
│       ├── classifier.onnx      # 分类器（拆分后）
│       ├── selected_tags.csv    # 标签列表
│       └── plugins/             # 插件目录
└── vector_db/                   # 向量数据库（自动生成）
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- ONNX Runtime
- FastAPI + Uvicorn
- OpenCV, Pillow, NumPy, Pandas

### 2. 安装依赖

```bash
pip install onnxruntime-gpu fastapi uvicorn opencv-python pillow numpy pandas
```

**可选依赖（用于向量缓存）：**
```bash
pip install chromadb
```

**GPU 加速支持：**
- **CUDA**: `pip install onnxruntime-gpu`
- **DirectML** (Windows): `pip install onnxruntime-directml`
- **TensorRT**: 需要安装 TensorRT 和 `onnxruntime-tensorrt`

### 3. 准备模型

将 WD14 ViT 模型文件放入 `model/vit/` 目录：

```
model/vit/
├── model.onnx           # 完整的 WD14 模型
├── selected_tags.csv    # 标签文件
└── config.json          # 模型配置
```

### 4. 配置文件

复制配置示例并修改：

```bash
cp config.example.json config.json
```

编辑 `config.json`：

```json
{
    "model": {
        "model_dir": "./model",
        "default_model": "vit"
    },
    "server": {
        "host": "0.0.0.0",
        "port": 8086
    },
    "inference": {
        "gpu_mem_limit": 10737418240,
        "device_id": 0
    }
}
```

### 5. 启动服务

```bash
python wd14_onnx_simple.py --config config.json
```

或使用默认配置：

```bash
python wd14_onnx_simple.py
```

服务将在 `http://localhost:8086` 启动。

## 📖 API 使用

### 单张图片打标

**端点：** `POST /interrogate`

**支持的请求格式：**

1. **文件上传（推荐）**
```bash
curl -X POST "http://localhost:8086/interrogate" \
  -F "image=@your_image.jpg" \
  -F "threshold=0.35"
```

2. **Base64 JSON**
```bash
curl -X POST "http://localhost:8086/interrogate" \
  -H "Content-Type: application/json" \
  -d '{
    "image": "base64_encoded_string",
    "threshold": 0.35
  }'
```

**响应格式：**
```json
{
  "ratings": {
    "general": 0.95,
    "sensitive": 0.02,
    "questionable": 0.01,
    "explicit": 0.02
  },
  "characters": {
    "hatsune_miku": 0.87,
    "kagamine_rin": 0.05
  },
  "tags": {
    "1girl": 0.98,
    "blue_eyes": 0.92,
    "long_hair": 0.89,
    "smile": 0.76
  }
}
```

**参数说明：**
- `image`: 图片文件、Base64 字符串或表单字段
- `threshold`: 标签阈值（0.0-1.0），默认 0.0 返回所有标签

### 批量打标

**端点：** `POST /interrogate_batch`

**请求：**
```bash
curl -X POST "http://localhost:8086/interrogate_batch" \
  -H "Content-Type: application/json" \
  -d '{
    "images": ["base64_string_1", "base64_string_2"],
    "threshold": 0.35
  }'
```

**响应：**
```json
{
  "results": [
    {
      "ratings": {"general": 0.95, ...},
      "characters": {"hatsune_miku": 0.87},
      "tags": {"1girl": 0.98, ...}
    },
    {
      "ratings": {...},
      "characters": {...},
      "tags": {...}
    }
  ],
  "total": 2,
  "batches": 1
}
```

### Web 界面

访问 `http://localhost:8086/` 可使用内置的 Web 测试界面。
#### 如果只是想脱离sd webui使用wd14的标签反推的简单使用场景，用它就行了
### 其他端点

**健康检查：** `GET /health`
```bash
curl http://localhost:8086/health
```

响应：
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "vit"
}
```

## 🔧 高级功能：角色插件扩展

### 为什么需要拆分模型？

如果你需要扩展**角色识别插件**（如识别特定动漫角色），必须使用拆分模型版本 (`wd14_onnx_split.py`)。原因：

1. **特征复用**：拆分后的特征提取器可以提取图像的 1024 维特征向量
2. **插件兼容**：角色插件可以基于相同的特征向量进行分类
3. **性能优化**：特征只需提取一次，可被多个分类器复用
4. **缓存支持**：支持向量数据库缓存，相同图片无需重复计算

### 步骤 1：拆分模型

首先，需要将完整的 WD14 模型拆分为特征提取器和分类器：

```bash
python split_model.py
```

这会在 `model/vit/` 目录生成两个文件：
- `feature_extractor.onnx` - 特征提取器（约 1.2GB）
- `classifier.onnx` - 分类器（约 43MB）

### 步骤 2：配置拆分版本

复制拆分版配置：

```bash
cp config_split.example.json config.json
```

编辑 `config.json`：

```json
{
  "model": {
    "model_dir": "./model",
    "default_model": "vit",
    "use_split_models": true
  },
  "vector_db": {
    "enabled": true,
    "path": "./vector_db",
    "collection": "wd14_features"
  },
  "server": {
    "host": "0.0.0.0",
    "port": 8087
  },
  "inference": {
    "gpu_mem_limit": 2147483648,
    "device_id": 0,
    "execution_providers": []
  }
}
```

关键配置项：
- `use_split_models: true` - 启用拆分模型模式
- `vector_db.enabled: true` - 启用向量缓存（推荐）

### 步骤 3：启动拆分版服务

```bash
python wd14_onnx_split.py --config config.json
```

服务将在 `http://localhost:8087` 启动。

### 关于角色插件扩展

当前版本提供了向量缓存基础设施，可用于构建自定义的角色识别系统：

1. **缓存加速**：启用 ChromaDB 缓存避免重复计算
2. **自定义分类器**：基于拆分模型架构训练自己的角色分类模型

**开发自定义插件的步骤：**
1. 使用拆分模型版本提取图像特征
2. 从向量缓存中dump向量数据，训练自己的 ONNX 分类器（输入 1024 维，输出角色概率）
3. 在应用层集成多个分类器进行角色识别

## ⚙️ 配置说明

### 环境变量优先级

配置加载优先级（从高到低）：
1. 命令行参数
2. 环境变量
3. 配置文件 (`config.json`)
4. 默认值

### 主要配置项

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `model.model_dir` | 模型目录 | `./model` |
| `model.default_model` | 默认模型类型 | `vit` |
| `model.use_split_models` | 使用拆分模型 | `false` |
| `server.host` | 服务器地址 | `0.0.0.0` |
| `server.port` | 服务器端口 | `8086` |
| `inference.gpu_mem_limit` | GPU 显存限制（字节） | `2GB` |
| `inference.device_id` | GPU 设备 ID | `0` |
| `vector_db.enabled` | 启用向量缓存 | `true` |
| `vector_db.path` | 向量数据库路径 | `./vector_db` |

### 环境变量

```bash
# 服务器配置
export PORT=8087
export HOST=0.0.0.0

# 推理配置
export GPU_MEM_LIMIT=2147483648
export DEVICE_ID=0

# 模型配置
export MODEL_DIR=./model
export DEFAULT_MODEL=vit
```

## 🎯 性能优化建议

### 1. GPU 加速

**NVIDIA GPU (CUDA)：**
```bash
pip install onnxruntime-gpu
```

配置会自动检测并使用 CUDA provider。

**Intel GPU (DirectML)：**
```bash
pip install onnxruntime-directml
```

在配置中设置：
```json
{
  "inference": {
    "execution_providers": ["DmlExecutionProvider"]
  }
}
```

**TensorRT (最高性能)：**
```bash
pip install onnxruntime-tensorrt
```

需要安装 TensorRT 库，并确保 `nvinfer_10.dll` 在系统路径中。

### 2. 向量缓存

启用 ChromaDB 缓存可显著提升重复图片的处理速度：

```bash
pip install chromadb
```

首次处理会较慢（需要提取特征并缓存），后续相同图片可直接从缓存读取，速度提升 10-50 倍。

### 3. 显存优化

对于显存有限的 GPU，调整 `gpu_mem_limit`：

```json
{
  "inference": {
    "gpu_mem_limit": 1073741824  // 1GB
  }
}
```

## 📝 常见问题

### Q: 如何选择使用哪个版本？

**使用 `wd14_onnx_simple.py`：**
- 只需要基础的 WD14 打标功能
- 不需要角色识别
- 追求简单部署

**使用 `wd14_onnx_split.py`：**
- 需要扩展角色识别插件
- 需要计算缓存特性

### Q: 模型拆分失败怎么办？

确保：
1. 安装了 `onnx` 库：`pip install onnx`
2. `model/vit/model.onnx` 文件存在且完整
3. 有足够的磁盘空间（拆分后会额外占用约 1.2GB）

### Q: 向量缓存占用多少空间？

每个图片的特征向量约 4KB（1024 维 float32）。10000 张图片约占用 40MB 存储空间。

### Q: 如何自定义阈值？

在 API 请求中传入 `threshold` 参数（0-1 之间）：
- 较低阈值（0.2-0.3）：更多标签，可能包含噪声
- 中等阈值（0.35-0.5）：平衡准确性和覆盖率
- 较高阈值（0.6+）：仅高置信度标签

对于角色和普通标签建议使用不同的置信度，一般建议调用方自行对角色标签再次应用至少0.5的阈值过滤，减少假阳性出现频率

## 📄 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📮 联系方式

如有问题，请提交 GitHub Issue。
