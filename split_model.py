"""
将 WD14 ViT 模型拆分为两个子模型：
1. feature_extractor.onnx - 从图像提取 1024 维特征向量
2. classifier.onnx - 从特征向量分类到 10861 个标签
"""

import onnx
from onnx import helper, TensorProto
import numpy as np


def split_model(model_path: str, output_dir: str = './model/vit'):
    """拆分模型为特征提取器和分类器"""
    
    print(f"加载模型: {model_path}")
    original_model = onnx.load(model_path)
    
    # 找到关键节点
    reduce_mean_node = None
    head_gemm_node = None
    
    for node in original_model.graph.node:
        if 'ReduceMean' in node.name:
            reduce_mean_node = node
        elif 'head/Gemm' in node.name:
            head_gemm_node = node
    
    if not reduce_mean_node or not head_gemm_node:
        raise ValueError("未找到关键的 ReduceMean 或 Gemm 节点")
    
    print(f"找到 ReduceMean 节点: {reduce_mean_node.name}")
    print(f"找到 Gemm 节点: {head_gemm_node.name}")
    
    # ========================================================================
    # 1. 创建特征提取模型 (feature_extractor.onnx)
    # ========================================================================
    print("\n创建特征提取模型...")
    
    # 获取原始模型的输入
    original_input = original_model.graph.input[0]
    
    # 特征提取模型的输出是 ReduceMean 的输出
    feature_output_name = reduce_mean_node.output[0]
    
    # 查找该输出的类型和形状信息
    feature_shape = None
    for value_info in original_model.graph.value_info:
        if value_info.name == feature_output_name:
            feature_shape = value_info.type.tensor_type.shape
            break
    
    # 如果找不到，尝试从其他来源推断
    if feature_shape is None:
        # ViT-Large 的特征维度通常是 1024
        feature_shape = helper.make_tensor_shape_proto([1, 1024])
    
    feature_output = helper.make_tensor_value_info(
        feature_output_name,
        TensorProto.FLOAT,
        ['batch_size', 1024]
    )
    
    # 收集特征提取模型需要的所有节点和初始化器
    feature_nodes = []
    feature_initializers = []
    feature_value_infos = []
    
    # 遍历所有节点，保留到达 ReduceMean 的节点
    visited = set()
    target_outputs = {feature_output_name}
    
    def collect_nodes(node):
        if node.name in visited:
            return
        visited.add(node.name)
        
        # 先递归收集输入依赖
        for input_name in node.input:
            for n in original_model.graph.node:
                if input_name in n.output and n.name not in visited:
                    collect_nodes(n)
        
        feature_nodes.append(node)
        
        # 添加相关的初始化器
        for input_name in node.input:
            for init in original_model.graph.initializer:
                if init.name == input_name and init not in feature_initializers:
                    feature_initializers.append(init)
    
    # 从 ReduceMean 节点开始反向收集
    collect_nodes(reduce_mean_node)
    
    # 构建特征提取模型
    feature_model = helper.make_model(
        helper.make_graph(
            nodes=feature_nodes,
            name='WD14_FeatureExtractor',
            inputs=[original_input],
            outputs=[feature_output],
            initializer=feature_initializers,
            value_info=feature_value_infos
        ),
        opset_imports=original_model.opset_import
    )
    
    # 设置元数据
    feature_model.doc_string = "WD14 Feature Extractor - Extracts 1024-dim features from images"
    feature_model.producer_name = "WD14 Model Splitter"
    
    # 验证并保存
    onnx.checker.check_model(feature_model)
    feature_output_path = f"{output_dir}/feature_extractor.onnx"
    onnx.save(feature_model, feature_output_path)
    print(f"✓ 特征提取模型已保存: {feature_output_path}")
    
    # ========================================================================
    # 2. 创建分类模型 (classifier.onnx)
    # ========================================================================
    print("\n创建分类模型...")
    
    # 分类模型的输入是特征向量
    classifier_input = helper.make_tensor_value_info(
        feature_output_name,
        TensorProto.FLOAT,
        ['batch_size', 1024]
    )
    
    # 分类模型的输出是原始模型的输出
    original_output = original_model.graph.output[0]
    
    # 分类模型只需要 Gemm 节点和 Sigmoid 节点
    classifier_nodes = [head_gemm_node]
    
    # 找到 Sigmoid 节点（最终的激活函数）
    sigmoid_node = None
    for node in original_model.graph.node:
        if 'final_act/Sigmoid' in node.name or ('Sigmoid' in node.op_type and head_gemm_node.output[0] in node.input):
            sigmoid_node = node
            break
    
    if sigmoid_node:
        classifier_nodes.append(sigmoid_node)
        # 直接使用原始输出定义
        classifier_output = helper.make_tensor_value_info(
            sigmoid_node.output[0],
            TensorProto.FLOAT,
            ['batch_size', 10861]
        )
    else:
        # 如果没有找到 Sigmoid，直接使用 Gemm 的输出
        classifier_output = helper.make_tensor_value_info(
            head_gemm_node.output[0],
            TensorProto.FLOAT,
            ['batch_size', 10861]
        )
    
    # 收集分类模型需要的初始化器（权重和偏置）
    classifier_initializers = []
    for init in original_model.graph.initializer:
        if init.name in head_gemm_node.input:
            classifier_initializers.append(init)
    
    # 构建分类模型
    classifier_model = helper.make_model(
        helper.make_graph(
            nodes=classifier_nodes,
            name='WD14_Classifier',
            inputs=[classifier_input],
            outputs=[classifier_output],
            initializer=classifier_initializers
        ),
        opset_imports=original_model.opset_import
    )
    
    # 设置元数据
    classifier_model.doc_string = "WD14 Classifier - Maps 1024-dim features to 10861 tags"
    classifier_model.producer_name = "WD14 Model Splitter"
    
    # 验证并保存
    onnx.checker.check_model(classifier_model)
    classifier_output_path = f"{output_dir}/classifier.onnx"
    onnx.save(classifier_model, classifier_output_path)
    print(f"✓ 分类模型已保存: {classifier_output_path}")
    
    print("\n" + "="*60)
    print("模型拆分完成！")
    print("="*60)
    print(f"特征提取模型: {feature_output_path}")
    print(f"  - 输入: 图像 (batch, 448, 448, 3)")
    print(f"  - 输出: 特征向量 (batch, 1024)")
    print(f"\n分类模型: {classifier_output_path}")
    print(f"  - 输入: 特征向量 (batch, 1024)")
    print(f"  - 输出: 标签置信度 (batch, 10861)")
    print("="*60)
    
    return feature_output_path, classifier_output_path


if __name__ == "__main__":
    model_path = './model/vit/model.onnx'
    split_model(model_path)
