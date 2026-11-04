"""Prepare the lightweight tokenizer and independent embedding configuration; never print keys."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from dotenv import dotenv_values, set_key

ROOT = Path(__file__).resolve().parents[1]
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configure", action="store_true")
    args = parser.parse_args()
    if args.configure:
        path = ROOT / ".env"
        if not path.exists():
            path.touch()
        current = dotenv_values(path)
        defaults = {
            "EMBEDDING_PROVIDER": "SiliconFlow",
            "EMBEDDING_BINDING": "openai",
            "EMBEDDING_MODEL": "BAAI/bge-m3",
            "EMBEDDING_DIM": "1024",
            "EMBEDDING_MODE": "real",
            "EMBEDDING_CALLS_ENABLED": "true",
            "EMBEDDING_TOKEN_LIMIT": "8192",
            "EMBEDDING_SEND_DIM": "false",
            "EMBEDDING_USE_BASE64": "false",
            "EMBEDDING_BATCH_SIZE": "4",
            "EMBEDDING_BATCH_TOKENS": "8000",
            "EMBEDDING_CONCURRENCY": "1",
            "EMBEDDING_MAX_RETRIES": "2",
            "EMBEDDING_TIMEOUT_SECONDS": "45",
            "EMBEDDING_MIN_INTERVAL_SECONDS": "2",
            "EMBEDDING_MAX_CALLS": "20",
            "EMBEDDING_BUDGET_ID": "bge-m3-pilot-20261030",
            "EMBEDDING_PRICE": "0",
            "EMBEDDING_MODEL_REVISION": "siliconflow-unversioned-20261030",
        }
        if not current.get("EMBEDDING_BINDING_HOST"):
            defaults["EMBEDDING_BASE_URL"] = "https://api.siliconflow.cn/v1"
        for name, value in defaults.items():
            # The only legacy dimension was 1536 with no production index. Explicitly requested model is BGE-M3.
            if not current.get(name) or name == "EMBEDDING_DIM" and current[name] == "1536":
                set_key(path, name, value, quote_mode="never")
        if "EMBEDDING_API_KEY" not in current and "EMBEDDING_BINDING_API_KEY" not in current:
            set_key(path, "EMBEDDING_API_KEY", "", quote_mode="never")
    target = ROOT / "data/tokenizers" / f"bge-m3-{REVISION}" / "tokenizer.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(".download")
        urllib.request.urlretrieve(
            f"https://huggingface.co/BAAI/bge-m3/resolve/{REVISION}/tokenizer.json", temporary
        )
        temporary.replace(target)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(target))
    target.with_name("manifest.json").write_text(
        json.dumps(
            {
                "model": "BAAI/bge-m3",
                "revision": REVISION,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "size": target.stat().st_size,
                "purpose": "Tokenizer only; no local model weights",
            },
            indent=2,
        ),
        "utf-8",
    )
    values = dotenv_values(ROOT / ".env")
    print(
        json.dumps(
            {
                "tokenizer_ready": True,
                "tokenizer_bytes": target.stat().st_size,
                "sample_local_tokens": len(
                    tokenizer.encode("Transformer 使用自注意力机制处理序列信息。").ids
                ),
                "embedding_key_present": bool(
                    values.get("EMBEDDING_API_KEY") or values.get("EMBEDDING_BINDING_API_KEY")
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
