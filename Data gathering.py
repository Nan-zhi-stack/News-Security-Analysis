"""
示例：社交媒体评论数据采集
"""

import asyncio
import aiohttp
import csv
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Dict, Any, Optional
import pathlib
import random
import time

# ========== 日志设置 ==========
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
)


# ========== 数据结构定义 ==========
@dataclass
class CommentItem:
    platform: str
    video_id: str
    comment_id: str
    content: str
    like_count: int
    publish_time: str  # ISO 格式字符串
    raw: Dict[str, Any]  # 原始字段（可选，便于调试）


# ========== 配置 ==========
BASE_URL = "https://example.com/api/comments"  # 占位符
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0; +https://example.com/bot)"
}
OUTPUT_DIR = pathlib.Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

MAX_CONCURRENCY = 5    # 并发请求数
RETRY_TIMES = 3        # 失败重试次数
SLEEP_BETWEEN_TASKS = (0.5, 1.5)  # 每次请求间的随机等待范围


# ========== 请求与重试 ==========
async def fetch_json(
    session: aiohttp.ClientSession,
    url: str,
    params: Dict[str, Any],
    retry: int = RETRY_TIMES,
) -> Optional[Dict[str, Any]]:
    """带重试与简单限流控制的 GET 请求"""
    for attempt in range(1, retry + 1):
        try:
            async with session.get(url, params=params, headers=HEADERS, timeout=10) as resp:
                if resp.status != 200:
                    logging.warning(f"HTTP {resp.status} for url={resp.url}")
                    continue
                data = await resp.json()
                await asyncio.sleep(random.uniform(*SLEEP_BETWEEN_TASKS))
                return data
        except Exception as e:
            logging.warning(f"Request error (attempt {attempt}): {e}")
            await asyncio.sleep(1.0 * attempt)
    logging.error(f"Failed to fetch url={url} after {retry} retries")
    return None


# ========== 解析逻辑（示例） ==========
def parse_comments_from_response(
    platform: str, video_id: str, data: Dict[str, Any]
) -> List[CommentItem]:
    
    items: List[CommentItem] = []
    comments = data.get("comments", [])
    for c in comments:
        try:
            ts = c.get("time", 0)
            dt = datetime.fromtimestamp(ts).isoformat() if ts else ""
            item = CommentItem(
                platform=platform,
                video_id=video_id,
                comment_id=str(c.get("id", "")),
                content=str(c.get("text", "")).strip(),
                like_count=int(c.get("likes", 0)),
                publish_time=dt,
                raw=c,
            )
            if item.content:
                items.append(item)
        except Exception as e:
            logging.debug(f"Parse error: {e} | c={c}")
    return items


# ========== 存储逻辑（CSV） ==========
def save_comments_to_csv(path: pathlib.Path, comments: List[CommentItem]) -> None:
    is_new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "platform",
                "video_id",
                "comment_id",
                "content",
                "like_count",
                "publish_time",
            ],
        )
        if is_new_file:
            writer.writeheader()
        for item in comments:
            row = asdict(item)
            row.pop("raw", None)  # 原始字段不写入 CSV，可单独存
            writer.writerow(row)


# ========== 主采集流程 ==========
async def crawl_comments_for_video(
    session: aiohttp.ClientSession,
    platform: str,
    video_id: str,
    max_pages: int = 5,
) -> List[CommentItem]:
    """
    针对单个视频/笔记抓取多页评论
    假设接口通过 page 参数分页
    """
    all_comments: List[CommentItem] = []
    for page in range(1, max_pages + 1):
        params = {
            "video_id": video_id,
            "page": page,
            "page_size": 50,
        }
        logging.info(f"[{platform}] Fetching video={video_id}, page={page}")
        data = await fetch_json(session, BASE_URL, params)
        if not data:
            break
        page_comments = parse_comments_from_response(platform, video_id, data)
        if not page_comments:
            logging.info(f"[{platform}] No more comments for video={video_id}")
            break
        all_comments.extend(page_comments)
    return all_comments


async def main():
    # 示例视频/笔记 ID 列表（实际使用时可来自搜索结果）
    douyin_videos = ["vid_dy_001", "vid_dy_002"]
    xhs_notes = ["note_xhs_001", "note_xhs_002"]

    csv_path = OUTPUT_DIR / "comments_sample.csv"

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENCY)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = []

        for vid in douyin_videos:
            tasks.append(
                crawl_comments_for_video(session, platform="douyin", video_id=vid)
            )

        for note_id in xhs_notes:
            tasks.append(
                crawl_comments_for_video(session, platform="xiaohongshu", video_id=note_id)
            )

        # 并发执行
        results = await asyncio.gather(*tasks)

    # 展平结果并保存
    all_comments: List[CommentItem] = [item for sub in results for item in sub]
    logging.info(f"Total comments fetched: {len(all_comments)}")
    save_comments_to_csv(csv_path, all_comments)


if __name__ == "__main__":
    t0 = time.time()
    asyncio.run(main())
    logging.info(f"Finished in {time.time() - t0:.2f}s")
