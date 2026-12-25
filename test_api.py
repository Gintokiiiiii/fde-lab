import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 从同目录的 .env 文件安全读取环境变量
load_dotenv()


def test_provider(name: str, env_key: str, base_url: str, model: str) -> None:
    api_key = os.getenv(env_key, "").strip()
    if not api_key or "在这里粘贴" in api_key:
        print(f"[跳过] {name}：尚未在 .env 中填写 {env_key}")
        return

    print(f"[测试中] 正在调用 {name} ({model})...")
    try:
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=30)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一名简洁专业的 AI 助手。"},
                {"role": "user", "content": "请用一句话向一位正在转行杭州 FDE 的软件工程本科生打个招呼。"},
            ],
            max_tokens=100,
        )
        reply = resp.choices[0].message.content.strip()
        usage = resp.usage
        print(f"[成功] {name} 回复：{reply}")
        if usage:
            print(
                f"       Token 消耗：输入 {usage.prompt_tokens} / 输出 {usage.completion_tokens} / 合计 {usage.total_tokens}"
            )
    except Exception as e:
        print(f"[失败] {name} 调用报错：{e}")


if __name__ == "__main__":
    print("=== Day 1 大模型 API 连通性验收 ===\n")
    test_provider(
        name="阿里云百炼 (通义千问)",
        env_key="DASHSCOPE_API_KEY",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen-plus",
    )
    print()
    test_provider(
        name="DeepSeek",
        env_key="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
    )
