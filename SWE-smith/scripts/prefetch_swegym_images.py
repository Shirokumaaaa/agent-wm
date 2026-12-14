#!/usr/bin/env python3
"""SWE-Gym 回归镜像预拉取：与推理解耦，幂等、并发、无限重试、磁盘水位保护。

为什么不直接用 run_swegym_watermark_regression.py 里的拉取：
  - 那边是串行拉取且绑定在 GPU 流水线里，等待期间 GPU 空转
  - 默认 900 秒超时，11GB 的 monai 镜像实测要 44 分钟，必然被砍
  - 跑完 cleanup_new_image 会删掉镜像，复跑要重拉

用法：
  python prefetch_swegym_images.py --dry-run          # 只看缺哪些
  python prefetch_swegym_images.py                     # 后台预拉（默认并发 2）
  python prefetch_swegym_images.py --workers 3 --only swegym-0169

产物：
  <run>/image-prefetch-state.json   进度，可被面板读取
  <run>/image-prefetch.log          逐次拉取日志
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_RUN = WORKSPACE / "artifacts/swegym-qwen3-coder-30b-pilot/regression-164-e2e-v1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def image_id(name):
    try:
        r = subprocess.run(["docker", "image", "inspect", name, "--format", "{{.Id}}"],
                           capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


DISK_PATH = "/var/lib/docker"


def free_gb(path=None):
    path = path or DISK_PATH
    try:
        return shutil.disk_usage(path).free / 1024 ** 3
    except OSError:
        return 0.0


def candidate_names(image, mirrors):
    """镜像代理候选：先走代理，最后回落到官方名。拉回来后统一改回官方 tag。"""
    repo = image[len("docker.io/"):] if image.startswith("docker.io/") else image
    names = [f"{m.rstrip('/')}/{repo}" for m in mirrors]
    return names + [image]


def pull_one(name, log_path, timeout, attempt_label):
    started = time.monotonic()
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{utc_now()}] attempt {attempt_label}: docker pull {name}\n")
        log.flush()
        proc = subprocess.Popen(["docker", "pull", name], stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            log.write(f"[{utc_now()}] timeout {timeout}s, terminate\n")
            log.flush()
            os.killpg(proc.pid, 15)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, 9)
                proc.wait()
    return proc.returncode == 0, time.monotonic() - started


def pull_with_retry(image, log_path, timeout, retries, min_free_gb, deadline_backoff, mirrors=()):
    """无限重试（retries<=0）或指定次数；已下载层会续传。mirrors 非空时逐个代理尝试。"""
    attempt = 0
    while True:
        attempt += 1
        if retries > 0 and attempt > retries:
            return False, attempt
        free = free_gb()
        if free < min_free_gb:
            print(f"  磁盘仅剩 {free:.1f}GB < {min_free_gb}GB，等待 300s 后重试", flush=True)
            time.sleep(300)
            continue
        errors = []
        for idx, name in enumerate(candidate_names(image, mirrors)):
            ok, elapsed = pull_one(name, log_path, timeout, f"{attempt}.{idx + 1}")
            if ok:
                if name != image:
                    subprocess.run(["docker", "tag", name, image],
                                   capture_output=True, text=True)
                    subprocess.run(["docker", "rmi", name], capture_output=True, text=True)
                print(f"  OK  {image.split('/')[-1]}  {elapsed:.0f}s  attempt={attempt}"
                      f"{'' if name == image else '  via=' + name.split('/')[0]}", flush=True)
                return True, attempt
            errors.append(f"{name.split('/')[0]}:{elapsed:.0f}s")
        delay = min(deadline_backoff * (2 ** min(attempt - 1, 5)), 600)
        print(f"  FAIL {image.split('/')[-1]}  {' '.join(errors)}  {delay:.0f}s 后重试", flush=True)
        time.sleep(delay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    ap.add_argument("--workers", type=int, default=2, help="并发拉取数，带宽有限时 2~3 足够")
    ap.add_argument("--timeout", type=int, default=5400, help="单次拉取超时秒数")
    ap.add_argument("--retries", type=int, default=0, help="0 表示无限重试")
    ap.add_argument("--backoff", type=int, default=60, help="首次退避秒数，之后翻倍")
    ap.add_argument("--min-free-gb", type=int, default=40, help="磁盘低于此值暂停")
    ap.add_argument("--disk-path", default="/var/lib/docker", help="用于水位检查的路径（容器内可用 /data1）")
    ap.add_argument("--only", default="", help="只处理指定 record_id，逗号分隔")
    ap.add_argument("--batch-index", type=int, default=0,
                    help="从 run/prefetch-batches.json 选择 1-based 批次；0 表示全部")
    ap.add_argument("--mirror", default="",
                    help="镜像代理前缀，逗号分隔，按顺序尝试，成功拉取后自动改回官方 tag")
    ap.add_argument("--expected-total", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    global DISK_PATH
    DISK_PATH = args.disk_path
    run = Path(args.run).expanduser().resolve()
    instances = json.loads((run / "instances.json").read_text(encoding="utf-8"))
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}
    if args.batch_index:
        batch_path = run / "prefetch-batches.json"
        batches = json.loads(batch_path.read_text(encoding="utf-8"))
        if not 1 <= args.batch_index <= len(batches):
            raise ValueError(f"batch-index must be in 1..{len(batches)}")
        wanted = set(batches[args.batch_index - 1]["record_ids"])
    if wanted:
        instances = [x for x in instances if x.get("instance_id") in wanted or x.get("record_id") in wanted]

    mapping = [(x.get("record_id") or x.get("instance_id"), x["image_name"]) for x in instances
               if x.get("image_name")]
    todo = [(rid, img) for rid, img in mapping if not image_id(img)]
    print(f"实例 {len(mapping)}  镜像需要 {len(mapping)}  已有 {len(mapping) - len(todo)}  缺 {len(todo)}")
    print(f"磁盘可用 {free_gb():.1f}GB   并发 {args.workers}   超时 {args.timeout}s   "
          f"重试 {'无限' if args.retries <= 0 else args.retries}   代理 {args.mirror or '无'}")

    if args.dry_run or not todo:
        for rid, img in todo[:20]:
            print(f"  缺 {rid:16s} {img}")
        if len(todo) > 20:
            print(f"  ... 另有 {len(todo) - 20} 个")
        return

    docker = shutil.which("docker")
    if docker is None:
        print("错误：当前环境没有 docker CLI，无法预拉镜像。请在有 Docker daemon 的宿主机运行。", file=sys.stderr)
        return 2
    info = subprocess.run([docker, "info"], capture_output=True, text=True)
    if info.returncode != 0:
        print("错误：docker daemon 不可用，无法预拉镜像。", file=sys.stderr)
        print((info.stderr or info.stdout).strip()[-2000:], file=sys.stderr)
        return 2

    state_path = run / "image-prefetch-state.json"
    log_path = run / "image-prefetch.log"
    done, failed = {}, {}
    previous = {}
    try:
        previous = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    previous_done = set(previous.get("done_list", []))
    previous_failed = set(previous.get("failed_list", []))
    target_ids = previous_done | previous_failed | {rid for rid, _ in todo}
    total_expected = max(int(previous.get("total", 0) or 0), args.expected_total, len(target_ids))

    def flush_state():
        done_ids = previous_done | set(done)
        failed_ids = (previous_failed | set(failed)) - done_ids
        payload = {"updated_at": utc_now(), "total": total_expected, "done": len(done_ids),
                   "failed": len(failed_ids), "free_gb": round(free_gb(), 1),
                   "done_list": sorted(done_ids)[:500], "failed_list": sorted(failed_ids)[:500]}
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(state_path)

    flush_state()
    mirrors = tuple(x.strip() for x in args.mirror.split(",") if x.strip())
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(pull_with_retry, img, log_path, args.timeout, args.retries,
                               args.min_free_gb, args.backoff, mirrors): (rid, img) for rid, img in todo}
        for fut in as_completed(futures):
            rid, img = futures[fut]
            ok, attempts = fut.result()
            (done if ok else failed)[rid] = {"image": img, "attempts": attempts}
            flush_state()
            print(f"[{len(done) + len(failed)}/{len(todo)}] {rid} {'完成' if ok else '失败'}",
                  flush=True)

    print(f"\n完成 {len(done)}  失败 {len(failed)}  剩余磁盘 {free_gb():.1f}GB")
    if failed:
        print("失败的记录：")
        for rid in sorted(failed):
            print(f"  {rid}  {failed[rid]['image']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
