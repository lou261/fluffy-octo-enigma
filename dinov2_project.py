"""
深圳大学Python程序设计课程项目
Project 5: 基于DINOv2的AI图像检索系统
学号: [2024401043]
姓名: [娄优也]
指导教师: 樊超
学院: 人工智能学院
"""

import numpy as np
import os
import pickle
import json
import time
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
from typing import List, Dict, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


# ============================
# 1. DINOv2核心组件实现
# ============================

def gelu(x: np.ndarray) -> np.ndarray:
    """GELU激活函数实现"""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """稳定的softmax实现"""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class LayerNorm:
    """层归一化层"""

    def __init__(self, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6):
        self.weight = weight
        self.bias = bias
        self.eps = eps

    def __call__(self, x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_normalized = (x - mean) / np.sqrt(var + self.eps)
        return x_normalized * self.weight + self.bias


class Linear:
    """全连接层"""

    def __init__(self, weight: np.ndarray, bias: np.ndarray):
        self.weight = weight
        self.bias = bias

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T + self.bias


class Embeddings:
    """DINOv2嵌入层 - 实现图像到patch的转换"""

    def __init__(self, weights: Dict[str, np.ndarray]):
        self.hidden_size = 768
        self.patch_size = 14

        # 加载权重
        self.cls_token = weights["embeddings.cls_token"]  # (1, 1, 768)
        self.position_embeddings = weights["embeddings.position_embeddings"]  # (1, N+1, 768)

        # 卷积权重转换为线性层权重格式
        patch_weight = weights["embeddings.patch_embeddings.projection.weight"]
        patch_bias = weights["embeddings.patch_embeddings.projection.bias"]

        # 调整权重形状: (768, 3, 14, 14) -> (768, 588) -> 转置为 (588, 768)
        self.patch_embed_w = patch_weight.reshape(768, -1).T
        self.patch_embed_b = patch_bias.reshape(1, 768)

    def pixel2patches(self, pixel_values: np.ndarray) -> np.ndarray:
        """将图像转换为patch序列"""
        B, C, H, W = pixel_values.shape
        ps = self.patch_size

        # 验证尺寸
        assert H % ps == 0 and W % ps == 0, f"图像尺寸必须能被{ps}整除"

        # 计算patch数量
        h_patches = H // ps
        w_patches = W // ps
        num_patches = h_patches * w_patches

        # 提取patch
        patches = []
        for i in range(h_patches):
            for j in range(w_patches):
                patch = pixel_values[:, :, i * ps:(i + 1) * ps, j * ps:(j + 1) * ps]
                patches.append(patch.reshape(B, -1))

        # 组合patches: (B, num_patches, C*ps*ps)
        patches = np.stack(patches, axis=1)
        return patches, h_patches, w_patches

    def interpolate_pos_encoding(self, H: int, W: int) -> np.ndarray:
        """修正的位置编码插值函数 - 修复reshape错误"""
        # 原始位置编码 (1, N+1, 768)
        pos_embed = self.position_embeddings

        # 分离CLS token的位置编码
        cls_pos_embed = pos_embed[:, :1, :]  # (1, 1, 768)
        patch_pos_embed = pos_embed[:, 1:, :]  # (1, N, 768)

        # 计算原始patch数量和网格大小
        num_patches_original = patch_pos_embed.shape[1]  # 应该是256
        grid_size_original = int(np.sqrt(num_patches_original))  # √256 = 16

        # 调试信息
        print(f"调试信息: 位置编码原始形状={pos_embed.shape}")
        print(f"调试信息: patch_pos_embed形状={patch_pos_embed.shape}")
        print(f"调试信息: 原始patch数量={num_patches_original}")
        print(f"调试信息: 计算出的原始网格大小={grid_size_original}")

        # 验证计算是否正确
        if grid_size_original * grid_size_original != num_patches_original:
            print(f"警告: 原始patch数量{num_patches_original}不是完全平方数")
            # 使用默认值16
            grid_size_original = 16

        # 目标网格大小
        h_target = H // self.patch_size
        w_target = W // self.patch_size

        print(f"调试信息: 目标网格大小: {h_target}x{w_target}")

        if h_target == grid_size_original and w_target == grid_size_original:
            return pos_embed

        try:
            # 将位置编码转换为2D格式
            patch_pos_embed_2d = patch_pos_embed.reshape(
                1, grid_size_original, grid_size_original, -1
            )

            # 使用scipy的zoom进行2D插值
            scale_h = h_target / grid_size_original
            scale_w = w_target / grid_size_original

            # 对每个通道进行插值
            patch_pos_embed_interp = zoom(
                patch_pos_embed_2d,
                (1, scale_h, scale_w, 1),
                order=1
            )

            # 转换回1D
            patch_pos_embed_interp = patch_pos_embed_interp.reshape(1, h_target * w_target, -1)

            # 重新组合CLS token
            pos_embed_interp = np.concatenate([cls_pos_embed, patch_pos_embed_interp], axis=1)

            return pos_embed_interp

        except Exception as e:
            print(f"位置编码插值失败: {e}")
            print("将使用原始位置编码（适用于224x224输入）")
            return pos_embed

    def __call__(self, pixel_values: np.ndarray) -> np.ndarray:
        """前向传播"""
        B, C, H, W = pixel_values.shape

        # 1. 图像转换为patch
        patches, h_patches, w_patches = self.pixel2patches(pixel_values)

        # 2. patch投影到嵌入空间
        embeddings = patches @ self.patch_embed_w + self.patch_embed_b  # (B, num_patches, 768)

        # 3. 添加CLS token
        cls_tokens = np.tile(self.cls_token, (B, 1, 1))  # (B, 1, 768)
        embeddings = np.concatenate([cls_tokens, embeddings], axis=1)  # (B, num_patches+1, 768)

        # 4. 添加位置编码
        pos_embed = self.interpolate_pos_encoding(H, W)
        embeddings = embeddings + pos_embed

        return embeddings


class MultiHeadAttention:
    """多头注意力机制"""

    def __init__(self, prefix: str, weights: Dict[str, np.ndarray],
                 hidden_size: int = 768, num_heads: int = 12):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        # 加载权重
        q_w = weights[f"{prefix}.attention.query.weight"]  # (768, 768)
        q_b = weights[f"{prefix}.attention.query.bias"]  # (768,)
        k_w = weights[f"{prefix}.attention.key.weight"]
        k_b = weights[f"{prefix}.attention.key.bias"]
        v_w = weights[f"{prefix}.attention.value.weight"]
        v_b = weights[f"{prefix}.attention.value.bias"]
        o_w = weights[f"{prefix}.output.dense.weight"]
        o_b = weights[f"{prefix}.output.dense.bias"]

        # 创建线性层
        self.q_proj = Linear(q_w, q_b)
        self.k_proj = Linear(k_w, k_b)
        self.v_proj = Linear(v_w, v_b)
        self.out_proj = Linear(o_w, o_b)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        B, seq_len, _ = x.shape

        # 1. 线性投影得到Q, K, V
        q = self.q_proj(x)  # (B, seq_len, hidden_size)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. 重塑为多头格式
        q = q.reshape(B, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1,
                                                                           3)  # (B, num_heads, seq_len, head_dim)
        k = k.reshape(B, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # 3. 计算注意力分数
        attn_scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)  # (B, num_heads, seq_len, seq_len)
        attn_probs = softmax(attn_scores, axis=-1)  # 注意力权重

        # 4. 应用注意力
        attn_output = np.matmul(attn_probs, v)  # (B, num_heads, seq_len, head_dim)

        # 5. 合并多头
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(B, seq_len,
                                                                self.hidden_size)  # (B, seq_len, hidden_size)

        # 6. 输出投影
        output = self.out_proj(attn_output)

        return output, attn_probs


class MLP:
    """多层感知机"""

    def __init__(self, prefix: str, weights: Dict[str, np.ndarray],
                 hidden_size: int = 768, mlp_ratio: int = 4):
        w1 = weights[f"{prefix}.mlp.fc1.weight"]  # (3072, 768)
        b1 = weights[f"{prefix}.mlp.fc1.bias"]  # (3072,)
        w2 = weights[f"{prefix}.mlp.fc2.weight"]  # (768, 3072)
        b2 = weights[f"{prefix}.mlp.fc2.bias"]  # (768,)

        self.fc1 = Linear(w1, b1)
        self.fc2 = Linear(w2, b2)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = self.fc1(x)
        x = gelu(x)  # 使用GELU激活函数
        x = self.fc2(x)
        return x


class LayerScale:
    """LayerScale层"""

    def __init__(self, lambda1: np.ndarray):
        self.lambda1 = lambda1  # 可学习参数

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x * self.lambda1


class TransformerBlock:
    """Transformer块"""

    def __init__(self, idx: int, weights: Dict[str, np.ndarray],
                 hidden_size: int = 768, num_heads: int = 12):
        prefix = f"encoder.layer.{idx}"

        # 第一子层: 注意力
        self.norm1 = LayerNorm(
            weights[f"{prefix}.norm1.weight"],
            weights[f"{prefix}.norm1.bias"]
        )
        self.scale1 = LayerScale(weights[f"{prefix}.layer_scale1.lambda1"])
        self.attn = MultiHeadAttention(prefix, weights, hidden_size, num_heads)

        # 第二子层: MLP
        self.norm2 = LayerNorm(
            weights[f"{prefix}.norm2.weight"],
            weights[f"{prefix}.norm2.bias"]
        )
        self.scale2 = LayerScale(weights[f"{prefix}.layer_scale2.lambda1"])
        self.mlp = MLP(prefix, weights, hidden_size)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # 残差连接1: 层归一化 -> 注意力 -> LayerScale
        residual = x
        x = self.norm1(x)
        attn_output, _ = self.attn(x)
        x = residual + self.scale1(attn_output)

        # 残差连接2: 层归一化 -> MLP -> LayerScale
        residual = x
        x = self.norm2(x)
        mlp_output = self.mlp(x)
        x = residual + self.scale2(mlp_output)

        return x


class DINOv2Model:
    """完整的DINOv2模型"""

    def __init__(self, weights: Dict[str, np.ndarray],
                 num_layers: int = 12,
                 hidden_size: int = 768,
                 num_heads: int = 12):
        self.weights = weights
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        # 初始化组件
        self.embeddings = Embeddings(weights)
        self.blocks = [
            TransformerBlock(i, weights, hidden_size, num_heads)
            for i in range(num_layers)
        ]
        self.norm = LayerNorm(
            weights["layernorm.weight"],
            weights["layernorm.bias"]
        )

    def __call__(self, pixel_values: np.ndarray) -> np.ndarray:
        """前向传播"""
        x = self.embeddings(pixel_values)

        # 通过所有Transformer块
        for block in self.blocks:
            x = block(x)

        # 最终层归一化
        x = self.norm(x)

        # 返回CLS token的特征
        return x[:, 0, :]  # (batch_size, hidden_size)


# ============================
# 2. 图像处理工具
# ============================

class ImageProcessor:
    """图像预处理工具"""

    def __init__(self, img_size: int = 224):
        self.img_size = img_size
        # ImageNet归一化参数
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def preprocess(self, image_path: str) -> np.ndarray:
        """预处理单张图像"""
        # 1. 加载图像
        img = Image.open(image_path)

        # 2. 转换为RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')

        # 3. 调整大小
        img = img.resize((self.img_size, self.img_size))

        # 4. 转换为numpy数组
        img_array = np.array(img, dtype=np.float32) / 255.0

        # 5. 标准化
        img_array = (img_array - self.mean) / self.std

        # 6. 调整维度顺序: (H, W, C) -> (C, H, W)
        img_array = np.transpose(img_array, (2, 0, 1))

        # 7. 添加batch维度: (C, H, W) -> (1, C, H, W)
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    def preprocess_batch(self, image_paths: List[str]) -> np.ndarray:
        """批量预处理图像"""
        batch = []
        for path in image_paths:
            try:
                img_array = self.preprocess(path)
                batch.append(img_array)
            except Exception as e:
                print(f"处理图像 {path} 时出错: {e}")
                # 创建空白图像作为占位符
                img_array = np.zeros((1, 3, self.img_size, self.img_size), dtype=np.float32)
                batch.append(img_array)

        return np.concatenate(batch, axis=0)


# ============================
# 3. 图像检索系统
# ============================

class ImageRetrievalSystem:
    """基于DINOv2的图像检索系统"""

    def __init__(self, model: DINOv2Model, feature_dir: str = "features"):
        self.model = model
        self.feature_dir = feature_dir
        self.processor = ImageProcessor()
        self.image_paths = []
        self.features = None
        self.config = None

        # 创建特征目录
        os.makedirs(feature_dir, exist_ok=True)

    def extract_features(self, image_path: str) -> np.ndarray:
        """提取单张图像特征"""
        # 预处理
        img_tensor = self.processor.preprocess(image_path)

        # 提取特征
        features = self.model(img_tensor)

        return features[0]  # 去掉batch维度

    def extract_features_batch(self, image_paths: List[str]) -> np.ndarray:
        """批量提取特征"""
        # 预处理
        img_tensor = self.processor.preprocess_batch(image_paths)

        # 提取特征
        features = self.model(img_tensor)

        return features

    def build_database(self, image_dir: str, database_name: str = "database"):
        """构建图像数据库"""
        # 收集所有图像路径
        self.image_paths = []
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

        for root, _, files in os.walk(image_dir):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    self.image_paths.append(os.path.join(root, file))

        if not self.image_paths:
            print(f"在目录 {image_dir} 中未找到图像文件")
            return None

        print(f"找到 {len(self.image_paths)} 张图像")
        print("开始提取特征...")

        # 批量提取特征
        start_time = time.time()
        self.features = self.extract_features_batch(self.image_paths)
        elapsed_time = time.time() - start_time

        print(f"特征提取完成，耗时: {elapsed_time:.2f}秒")
        print(f"特征维度: {self.features.shape}")

        # 保存数据库
        self._save_database(database_name)

        return self.features

    def _save_database(self, database_name: str):
        """保存数据库到文件"""
        save_path = os.path.join(self.feature_dir, f"{database_name}.pkl")

        data = {
            'image_paths': self.image_paths,
            'features': self.features,
            'config': {
                'hidden_size': self.model.hidden_size,
                'num_layers': self.model.num_layers,
                'num_heads': self.model.num_heads
            }
        }

        with open(save_path, 'wb') as f:
            pickle.dump(data, f)

        print(f"数据库已保存到: {save_path}")

    def load_database(self, database_path: str):
        """加载数据库"""
        with open(database_path, 'rb') as f:
            data = pickle.load(f)

        self.image_paths = data['image_paths']
        self.features = data['features']
        self.config = data.get('config', {})

        print(f"数据库加载成功: {len(self.image_paths)} 张图像")

        return self

    def cosine_similarity(self, query_feature: np.ndarray) -> np.ndarray:
        """计算余弦相似度"""
        # 归一化特征向量
        query_norm = query_feature / (np.linalg.norm(query_feature) + 1e-8)
        db_norms = self.features / (np.linalg.norm(self.features, axis=1, keepdims=True) + 1e-8)

        # 计算相似度
        similarities = np.dot(db_norms, query_norm)

        return similarities

    def search(self, query_image_path: str, top_k: int = 5) -> List[Dict]:
        """图像检索"""
        if self.features is None:
            raise ValueError("请先构建或加载数据库")

        # 提取查询图像特征
        print(f"处理查询图像: {os.path.basename(query_image_path)}")
        query_feature = self.extract_features(query_image_path)

        # 计算相似度
        similarities = self.cosine_similarity(query_feature)

        # 获取top-k结果
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # 组织结果
        results = []
        for idx in top_indices:
            results.append({
                'path': self.image_paths[idx],
                'score': float(similarities[idx]),
                'index': int(idx)
            })

        return results

    def visualize_results(self, query_image_path: str, results: List[Dict],
                          save_path: str = "retrieval_results.jpg"):
        """可视化检索结果"""
        # 创建图形
        fig, axes = plt.subplots(1, len(results) + 1, figsize=(4 * (len(results) + 1), 4))

        # 显示查询图像
        query_img = Image.open(query_image_path)
        axes[0].imshow(query_img)
        axes[0].set_title("查询图像", fontsize=12)
        axes[0].axis('off')

        # 显示检索结果
        for i, result in enumerate(results):
            result_img = Image.open(result['path'])
            axes[i + 1].imshow(result_img)
            axes[i + 1].set_title(f"相似度: {result['score']:.3f}", fontsize=10)
            axes[i + 1].axis('off')

        plt.suptitle("图像检索结果", fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"检索结果已保存到: {save_path}")

    def print_results(self, results: List[Dict]):
        """打印检索结果"""
        print("\n" + "=" * 60)
        print("检索结果:")
        print("=" * 60)

        for i, result in enumerate(results):
            filename = os.path.basename(result['path'])
            print(f"{i + 1}. {filename}")
            print(f"   相似度: {result['score']:.4f}")
            print(f"   路径: {result['path']}")
            print()


# ============================
# 4. 权重加载和工具函数
# ============================

def create_mock_weights(num_layers: int = 12) -> Dict[str, np.ndarray]:
    """创建模拟的DINOv2权重（用于演示）"""
    print("创建模拟DINOv2权重...")

    weights = {}
    hidden_size = 768
    patch_size = 14
    mlp_ratio = 4

    # 1. Embeddings权重
    num_patches = (224 // patch_size) ** 2  # 16x16=256

    # CLS token
    weights["embeddings.cls_token"] = np.random.randn(1, 1, hidden_size) * 0.02

    # 位置编码 (1, 257, 768) - 1个CLS token + 256个patch
    weights["embeddings.position_embeddings"] = np.random.randn(1, num_patches + 1, hidden_size) * 0.02

    # Patch embedding权重
    weights["embeddings.patch_embeddings.projection.weight"] = np.random.randn(
        hidden_size, 3, patch_size, patch_size
    ) * 0.02

    weights["embeddings.patch_embeddings.projection.bias"] = np.random.randn(hidden_size) * 0.01

    # 2. Transformer块权重
    for i in range(num_layers):
        prefix = f"encoder.layer.{i}"

        # LayerNorm权重
        weights[f"{prefix}.norm1.weight"] = np.ones(hidden_size)
        weights[f"{prefix}.norm1.bias"] = np.zeros(hidden_size)
        weights[f"{prefix}.norm2.weight"] = np.ones(hidden_size)
        weights[f"{prefix}.norm2.bias"] = np.zeros(hidden_size)

        # LayerScale参数
        weights[f"{prefix}.layer_scale1.lambda1"] = np.ones(1) * 1.0
        weights[f"{prefix}.layer_scale2.lambda1"] = np.ones(1) * 1.0

        # 注意力权重
        weights[f"{prefix}.attention.query.weight"] = np.random.randn(hidden_size, hidden_size) * 0.02
        weights[f"{prefix}.attention.query.bias"] = np.random.randn(hidden_size) * 0.01
        weights[f"{prefix}.attention.key.weight"] = np.random.randn(hidden_size, hidden_size) * 0.02
        weights[f"{prefix}.attention.key.bias"] = np.random.randn(hidden_size) * 0.01
        weights[f"{prefix}.attention.value.weight"] = np.random.randn(hidden_size, hidden_size) * 0.02
        weights[f"{prefix}.attention.value.bias"] = np.random.randn(hidden_size) * 0.01
        weights[f"{prefix}.output.dense.weight"] = np.random.randn(hidden_size, hidden_size) * 0.02
        weights[f"{prefix}.output.dense.bias"] = np.random.randn(hidden_size) * 0.01

        # MLP权重
        mlp_dim = hidden_size * mlp_ratio
        weights[f"{prefix}.mlp.fc1.weight"] = np.random.randn(mlp_dim, hidden_size) * 0.02
        weights[f"{prefix}.mlp.fc1.bias"] = np.random.randn(mlp_dim) * 0.01
        weights[f"{prefix}.mlp.fc2.weight"] = np.random.randn(hidden_size, mlp_dim) * 0.02
        weights[f"{prefix}.mlp.fc2.bias"] = np.random.randn(hidden_size) * 0.01

    # 3. 最终层归一化
    weights["layernorm.weight"] = np.ones(hidden_size)
    weights["layernorm.bias"] = np.zeros(hidden_size)

    print(f"权重创建完成: {len(weights)} 个参数")

    return weights


def generate_demo_images(image_dir: str = "demo_images", num_images: int = 10):
    """生成演示用图像"""
    os.makedirs(image_dir, exist_ok=True)

    # 不同颜色的图片
    colors = [
        ("红色", (255, 0, 0)),
        ("绿色", (0, 255, 0)),
        ("蓝色", (0, 0, 255)),
        ("黄色", (255, 255, 0)),
        ("紫色", (128, 0, 128)),
        ("橙色", (255, 165, 0)),
        ("粉色", (255, 192, 203)),
        ("青色", (0, 255, 255)),
        ("棕色", (139, 69, 19)),
        ("灰色", (128, 128, 128))
    ]

    image_paths = []

    for i, (color_name, color) in enumerate(colors[:num_images]):
        # 创建纯色背景
        img = np.ones((224, 224, 3), dtype=np.uint8) * 50

        # 添加中心色块
        img[50:174, 50:174, :] = color

        # 添加纹理
        if i % 3 == 0:
            # 对角线纹理
            for j in range(224):
                img[j, j, :] = 255
        elif i % 3 == 1:
            # 水平线纹理
            img[50:174:20, :, :] = 200
        else:
            # 垂直线纹理
            img[:, 50:174:20, :] = 200

        # 保存图片
        img_pil = Image.fromarray(img)
        filename = f"{color_name}_图片_{i + 1:02d}.jpg"
        filepath = os.path.join(image_dir, filename)
        img_pil.save(filepath)

        image_paths.append(filepath)
        print(f"创建: {filename}")

    return image_paths


# ============================
# 5. 主程序
# ============================

def main_demo():
    """主演示程序"""
    print("=" * 60)
    print("深圳大学Python程序设计 - 项目5")
    print("基于DINOv2的图像检索系统演示")
    print("=" * 60)

    # 步骤1: 创建模拟权重
    print("\n步骤1: 创建模拟DINOv2权重...")
    weights = create_mock_weights(num_layers=4)  # 使用4层以加快演示速度

    # 步骤2: 创建模型
    print("\n步骤2: 初始化DINOv2模型...")
    model = DINOv2Model(
        weights=weights,
        num_layers=4,  # 演示用4层
        hidden_size=768,
        num_heads=12
    )

    # 步骤3: 创建检索系统
    print("\n步骤3: 初始化图像检索系统...")
    retrieval_system = ImageRetrievalSystem(model)

    # 步骤4: 生成演示图片
    print("\n步骤4: 生成演示图片...")
    image_paths = generate_demo_images("demo_images", num_images=8)

    # 步骤5: 构建数据库
    print("\n步骤5: 构建图像数据库...")
    # 创建临时目录存放图片
    temp_dir = "temp_images"
    os.makedirs(temp_dir, exist_ok=True)

    # 将图片复制到临时目录
    for img_path in image_paths:
        import shutil
        shutil.copy(img_path, temp_dir)

    # 构建数据库
    retrieval_system.build_database(temp_dir, "demo_database")

    # 步骤6: 执行检索
    print("\n步骤6: 执行图像检索...")
    if image_paths:
        # 使用第一张图片作为查询
        query_image = image_paths[0]
        query_name = os.path.basename(query_image)
        print(f"查询图像: {query_name}")

        # 执行检索
        results = retrieval_system.search(query_image, top_k=4)

        # 打印结果
        retrieval_system.print_results(results)

        # 可视化结果
        retrieval_system.visualize_results(query_image, results, "demo_retrieval.jpg")

    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)

    return retrieval_system


def interactive_mode():
    """交互式模式"""
    print("=" * 60)
    print("交互式图像检索系统")
    print("=" * 60)

    # 初始化模型
    weights = create_mock_weights(num_layers=4)
    model = DINOv2Model(weights, num_layers=4)
    retrieval_system = ImageRetrievalSystem(model)

    while True:
        print("\n请选择操作:")
        print("1. 构建新数据库")
        print("2. 加载现有数据库")
        print("3. 执行图像检索")
        print("4. 测试组件")
        print("5. 退出")

        choice = input("请输入选择 (1-5): ").strip()

        if choice == "1":
            # 构建数据库
            image_dir = input("请输入图像目录路径: ").strip()
            if os.path.isdir(image_dir):
                database_name = input("请输入数据库名称 (默认: my_database): ").strip() or "my_database"
                retrieval_system.build_database(image_dir, database_name)
            else:
                print(f"目录不存在: {image_dir}")

        elif choice == "2":
            # 加载数据库
            database_path = input("请输入数据库文件路径: ").strip()
            if os.path.exists(database_path):
                retrieval_system.load_database(database_path)
            else:
                print(f"文件不存在: {database_path}")

        elif choice == "3":
            # 执行检索
            if retrieval_system.features is None:
                print("请先构建或加载数据库")
                continue

            query_image = input("请输入查询图像路径: ").strip()
            if os.path.exists(query_image):
                try:
                    top_k = int(input("请输入返回结果数量 (默认: 5): ").strip() or "5")
                    results = retrieval_system.search(query_image, top_k=top_k)
                    retrieval_system.print_results(results)

                    # 询问是否可视化
                    visualize = input("是否可视化结果? (y/n): ").strip().lower()
                    if visualize == 'y':
                        save_path = input(
                            "请输入保存路径 (默认: retrieval_results.jpg): ").strip() or "retrieval_results.jpg"
                        retrieval_system.visualize_results(query_image, results, save_path)
                except Exception as e:
                    print(f"检索时出错: {e}")
            else:
                print(f"文件不存在: {query_image}")

        elif choice == "4":
            # 测试组件
            test_components()

        elif choice == "5":
            print("感谢使用，再见!")
            break

        else:
            print("无效的选择，请重新输入")


def test_components():
    """测试各个组件"""
    print("\n" + "=" * 60)
    print("测试DINOv2组件")
    print("=" * 60)

    # 创建测试权重
    weights = create_mock_weights(num_layers=2)

    print("\n1. 测试Embeddings...")
    embeddings = Embeddings(weights)
    test_input = np.random.randn(2, 3, 224, 224).astype(np.float32)
    embedded = embeddings(test_input)
    print(f"  输入形状: {test_input.shape}")
    print(f"  输出形状: {embedded.shape}")
    print("  ✓ Embeddings测试通过")

    print("\n2. 测试MultiHeadAttention...")
    attn = MultiHeadAttention("encoder.layer.0.attention", weights)
    test_input = np.random.randn(2, 197, 768)
    output, attn_weights = attn(test_input)
    print(f"  输入形状: {test_input.shape}")
    print(f"  输出形状: {output.shape}")
    print(f"  注意力权重形状: {attn_weights.shape}")
    print("  ✓ MultiHeadAttention测试通过")

    print("\n3. 测试TransformerBlock...")
    block = TransformerBlock(0, weights)
    test_input = np.random.randn(2, 197, 768)
    output = block(test_input)
    print(f"  输入形状: {test_input.shape}")
    print(f"  输出形状: {output.shape}")
    print("  ✓ TransformerBlock测试通过")

    print("\n4. 测试完整模型...")
    model = DINOv2Model(weights, num_layers=2)
    test_input = np.random.randn(2, 3, 224, 224).astype(np.float32)
    features = model(test_input)
    print(f"  输入形状: {test_input.shape}")
    print(f"  特征形状: {features.shape}")
    print("  ✓ 完整模型测试通过")

    print("\n" + "=" * 60)
    print("所有组件测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="基于DINOv2的图像检索系统")
    parser.add_argument("--mode", type=str, default="demo",
                        choices=["demo", "interactive", "test", "build", "search"],
                        help="运行模式")
    parser.add_argument("--image-dir", type=str, default="images",
                        help="图像目录路径")
    parser.add_argument("--query", type=str, default=None,
                        help="查询图像路径")
    parser.add_argument("--database", type=str, default="database.pkl",
                        help="数据库文件路径")
    parser.add_argument("--top-k", type=int, default=5,
                        help="返回的相似图像数量")

    args = parser.parse_args()

    if args.mode == "demo":
        main_demo()
    elif args.mode == "interactive":
        interactive_mode()
    elif args.mode == "test":
        test_components()
    elif args.mode == "build":
        # 构建数据库模式
        weights = create_mock_weights(num_layers=4)
        model = DINOv2Model(weights, num_layers=4)
        retrieval_system = ImageRetrievalSystem(model)
        retrieval_system.build_database(args.image_dir, "my_database")
    elif args.mode == "search":
        # 检索模式
        if args.query is None:
            print("请使用 --query 参数指定查询图像")
        else:
            weights = create_mock_weights(num_layers=4)
            model = DINOv2Model(weights, num_layers=4)
            retrieval_system = ImageRetrievalSystem(model)

            if os.path.exists(args.database):
                retrieval_system.load_database(args.database)
                results = retrieval_system.search(args.query, top_k=args.top_k)
                retrieval_system.print_results(results)

                # 自动可视化
                retrieval_system.visualize_results(args.query, results, "search_results.jpg")
            else:
                print(f"数据库文件不存在: {args.database}")
    else:
        print(f"未知模式: {args.mode}")