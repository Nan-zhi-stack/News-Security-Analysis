import os
import re
import jieba
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from typing import List, Dict

# ==================== 配置区域 ====================

DATA_PATH = "comments_clean.csv"   # 你的清洗后评论文件
TEXT_COL = "content"               # 文本列名
MODEL_NAME = "hfl/chinese-roberta-wwm-ext"  # 中文 BERT
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

K = 5                # 聚类个数 = 5 个情绪维度
MAX_LEN = 64         # BERT 输入最大长度
BATCH_SIZE = 32      # BERT 编码 batch 大小
MAX_SAMPLES = 5000   # 若数据太多，可先采样一部分做可视化

OUTPUT_FIG = "tsne_emotion_clusters.png"

# 如果你本机有中文字体（比如 Windows 的 simhei），可以在这里写路径，避免中文乱码
CHINESE_FONT_PATH = ""  # 比如 "C:/Windows/Fonts/simhei.ttf"


# ==================== 一些工具函数 ====================

def load_font():
    if CHINESE_FONT_PATH and os.path.exists(CHINESE_FONT_PATH):
        return fm.FontProperties(fname=CHINESE_FONT_PATH)
    return None


def simple_clean(text: str) -> str:
    """简单再清洗一遍，防止奇怪符号影响向量"""
    text = str(text)
    text = re.sub(r"http[s]?://\S+", "", text)
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_data(path: str, text_col: str, max_samples: int = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=[text_col])
    df[text_col] = df[text_col].astype(str).apply(simple_clean)
    df = df[df[text_col].str.strip().astype(bool)]
    df = df.drop_duplicates(subset=[text_col])
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    return df


# ==================== BERT 句向量 ====================

def build_bert_encoder(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def encode_batch(text_batch: List[str], tokenizer, model) -> np.ndarray:
    encoded = tokenizer(
        text_batch,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(DEVICE)

    outputs = model(**encoded)
    last_hidden = outputs.last_hidden_state        # [bs, seq, hidden]
    mask = encoded["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
    masked = last_hidden * mask
    summed = masked.sum(dim=1)
    lengths = mask.sum(dim=1)                      # 有效 token 数
    sent_emb = summed / lengths                   # mean-pooling
    return sent_emb.cpu().numpy()


def encode_corpus(texts: List[str], tokenizer, model) -> np.ndarray:
    all_embeds = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        emb = encode_batch(batch, tokenizer, model)
        all_embeds.append(emb)
        print(f"Encoded {min(i+BATCH_SIZE, len(texts))}/{len(texts)}", end="\r")
    print()
    return np.vstack(all_embeds)


# ==================== 聚类 + 关键词抽取 ====================

def cluster_embeddings(embeddings: np.ndarray, k: int) -> np.ndarray:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(embeddings)
    return labels


def get_top_words_per_cluster(df: pd.DataFrame, text_col: str,
                              cluster_col: str = "cluster",
                              topn: int = 10) -> Dict[int, List[str]]:
    """
    使用 TF-IDF 抽取每个聚类的代表性关键词
    假设文本已经大致分词；若没有，可在这里用 jieba 分词
    """
    cluster_keywords = {}
    for c in sorted(df[cluster_col].unique()):
        sub = df[df[cluster_col] == c]
        docs = sub[text_col].tolist()

        # 若文本未分词，可先用 jieba.cut
        def tokenize(s):
            return " ".join(jieba.lcut(s))

        docs_tok = [tokenize(s) for s in docs]

        vectorizer = TfidfVectorizer(max_features=2000)
        X = vectorizer.fit_transform(docs_tok)
        # 取 tf-idf 最大的前 topn 个词
        scores = X.mean(axis=0).A1
        indices = np.argsort(scores)[::-1][:topn]
        words = [vectorizer.get_feature_names_out()[i] for i in indices]
        cluster_keywords[c] = words
    return cluster_keywords


# ==================== t-SNE + 可视化 ====================

def tsne_and_plot(df: pd.DataFrame,
                  embeddings: np.ndarray,
                  cluster_col: str = "cluster",
                  output_path: str = "tsne_emotion_clusters.png"):

    print("Running t-SNE (this may take 1–2 minutes)...")
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        n_iter=1000,
        random_state=42,
    )
    emb_2d = tsne.fit_transform(embeddings)
    df["tsne_x"] = emb_2d[:, 0]
    df["tsne_y"] = emb_2d[:, 1]

    font = load_font()

    # 情绪维度颜色映射（你可以改成自己喜欢的颜色）
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

    plt.figure(figsize=(8, 6))
    for idx, c in enumerate(sorted(df[cluster_col].unique())):
        sub = df[df[cluster_col] == c]
        plt.scatter(
            sub["tsne_x"], sub["tsne_y"],
            s=6, alpha=0.6,
            color=colors[idx % len(colors)],
            label=f"Cluster {c}"
        )

        # 在每个簇中心画一个文字标签（后面会替换成情绪维度名称）
        cx = sub["tsne_x"].median()
        cy = sub["tsne_y"].median()
        plt.text(
            cx, cy,
            f"Cluster {c}",
            fontsize=11, weight="bold",
            fontproperties=font
        )

    plt.title("t-SNE 可视化：情绪价值聚类结果", fontproperties=font)
    plt.xlabel("Dimension 1", fontproperties=font)
    plt.ylabel("Dimension 2", fontproperties=font)
    plt.legend(prop=font, markerscale=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Saved figure to {output_path}")


# ==================== 主流程 ====================

def main():
    print("1) 读取数据 …")
    df = load_data(DATA_PATH, TEXT_COL, max_samples=MAX_SAMPLES)
    print(f"Loaded {len(df)} comments.")

    texts = df[TEXT_COL].astype(str).tolist()

    print("2) 加载 BERT 模型 …")
    tokenizer, model = build_bert_encoder(MODEL_NAME)

    print("3) 编码句向量 …")
    embeddings = encode_corpus(texts, tokenizer, model)
    print("Embeddings shape:", embeddings.shape)

    print("4) KMeans 聚类 …")
    labels = cluster_embeddings(embeddings, K)
    df["cluster"] = labels

    print("5) 每簇高频关键词（用于命名情绪维度） …")
    cluster_keywords = get_top_words_per_cluster(df, TEXT_COL, "cluster", topn=10)
    for c, words in cluster_keywords.items():
        print(f"Cluster {c}: {' | '.join(words)}")

    # 这里打印出来之后，你可以手动决定：
    # 例如 Cluster 0 = '治愈感', Cluster 1 = '氛围感' 等
    # 再把情绪标签写在图上（你可以改 tsne_and_plot 里 text 的内容）

    print("6) t-SNE 降维 + 可视化 …")
    tsne_and_plot(df, embeddings, "cluster", OUTPUT_FIG)


if __name__ == "__main__":
    main()
