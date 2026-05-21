"""
Minimal tool untuk consult DeepSeek API. Usage:
    python consult.py <prompt_file.md> [--model deepseek-reasoner|deepseek-chat] [--out output.md]

Baca API key dari raw/.env.txt. Save prompt+response ke consultations/<timestamp>_<slug>.md.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV = ROOT / "raw" / ".env.txt"
OUT_DIR = ROOT / "consultations"
OUT_DIR.mkdir(exist_ok=True)


def load_key():
    for line in ENV.read_text().splitlines():
        if line.startswith("DEEPSEEK_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("DEEPSEEK_API_KEY not found in raw/.env.txt")


def call(prompt: str, model: str = "deepseek-reasoner", system: str | None = None, max_tokens: int = 8000):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
    }).encode()

    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {load_key()}",
        },
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt_file", type=Path)
    ap.add_argument("--model", default="deepseek-reasoner")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--system", default=None, help="optional system prompt file")
    args = ap.parse_args()

    prompt = args.prompt_file.read_text(encoding="utf-8")
    system = None
    if args.system:
        system = Path(args.system).read_text(encoding="utf-8")

    t0 = time.time()
    resp = call(prompt, model=args.model, system=system)
    elapsed = time.time() - t0

    choice = resp["choices"][0]["message"]
    content = choice.get("content", "")
    reasoning = choice.get("reasoning_content", "")
    usage = resp.get("usage", {})

    stamp = time.strftime("%Y%m%d-%H%M%S")
    slug = args.prompt_file.stem
    out = args.out or OUT_DIR / f"{stamp}_{args.model}_{slug}.md"

    lines = [
        f"# Consultation: {slug}",
        f"- model: {args.model}",
        f"- timestamp: {stamp}",
        f"- tokens: prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')} total={usage.get('total_tokens')}",
        f"- elapsed: {elapsed:.1f}s",
        "",
        "## Prompt",
        "",
        prompt,
        "",
    ]
    if reasoning:
        lines += [
            "## Reasoning (CoT)",
            "",
            reasoning,
            "",
        ]
    lines += [
        "## Response",
        "",
        content,
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved to: {out}")
    print(f"Tokens: {usage.get('total_tokens')}  Elapsed: {elapsed:.1f}s")
    # also print to stdout for immediate inspection (short)
    print("=" * 60)
    print(content[:3000])
    if len(content) > 3000:
        print(f"\n... [{len(content) - 3000} more chars in {out.name}]")


if __name__ == "__main__":
    main()
