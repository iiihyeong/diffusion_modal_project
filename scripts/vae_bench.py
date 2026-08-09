"""Measure CPU VAE encoding throughput per resolution condition, and use
the measurement to project how many images fit in a 10/30/60-minute
caching budget. Run BEFORE `scripts/vae_encode_cache.py` -- this project's
convention (see README (c)/(i)) is to measure a cost/compute budget before
committing to a subset size, not guess one.

Run as: python -m scripts.vae_bench [--n-samples N] [--batch-size B]
"""
import argparse
import json
import time

from vae.pretrained import load_vae, encode
from vae.datasets import load_cifar10, load_celeba

CONDITIONS = {
    "A": dict(loader="cifar10", upsample_to=None, label="CIFAR-10 32x32 (native)"),
    "B": dict(loader="cifar10", upsample_to=128, label="CIFAR-10 -> 128x128 (upsampled)"),
    "C": dict(loader="celeba", upsample_to=128, label="CelebA 128x128 (in-domain)"),
}
BUDGETS_MIN = [10, 30, 60]


def parse_args():
    parser = argparse.ArgumentParser(description="Per-image CPU VAE encoding speed, by resolution condition")
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=["A", "B", "C"])
    parser.add_argument("--n-samples", type=int, default=100, help="images to time per condition")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--random-state", type=int, default=1)
    parser.add_argument("--out", type=str, default="assets/vae_bench_results.json")
    return parser.parse_args()


def load_condition_images(cond_key, n_samples, random_state):
    spec = CONDITIONS[cond_key]
    if spec["loader"] == "cifar10":
        return load_cifar10(n_samples, upsample_to=spec["upsample_to"], random_state=random_state)
    return load_celeba(n_samples, size=spec["upsample_to"], random_state=random_state)


def bench_condition(cond_key, n_samples, batch_size, random_state):
    spec = CONDITIONS[cond_key]
    print(f"\n=== condition {cond_key}: {spec['label']} ===")
    try:
        images_01 = load_condition_images(cond_key, n_samples, random_state)
    except Exception as e:
        print(f"  SKIPPED -- data load failed: {type(e).__name__}: {str(e)[:200]}")
        return {"condition": cond_key, "label": spec["label"], "status": "skipped",
                "reason": f"{type(e).__name__}: {str(e)[:200]}"}

    vae = load_vae()

    # one warmup batch, excluded from timing -- first call pays for lazy
    # CPU kernel dispatch/threadpool setup, which would otherwise bias the
    # per-image estimate on small n_samples.
    encode(vae, images_01[:min(batch_size, images_01.shape[0])])

    t0 = time.time()
    n_done = 0
    for start in range(0, images_01.shape[0], batch_size):
        batch = images_01[start:start + batch_size]
        encode(vae, batch)
        n_done += batch.shape[0]
    elapsed = time.time() - t0
    per_image = elapsed / n_done

    print(f"  n={n_done}  total={elapsed:.2f}s  per-image={per_image * 1000:.1f}ms  ({1 / per_image:.2f} img/s)")

    budgets = {f"{b}min": int((b * 60) / per_image) for b in BUDGETS_MIN}
    for b, count in budgets.items():
        print(f"  budget {b:>5}: ~{count} images")

    return {"condition": cond_key, "label": spec["label"], "status": "ok",
            "n_timed": n_done, "elapsed_sec": elapsed, "per_image_sec": per_image,
            "budget_images": budgets}


def main():
    args = parse_args()
    results = [bench_condition(c, args.n_samples, args.batch_size, args.random_state)
               for c in args.conditions]

    print("\n=== summary ===")
    print(f"{'condition':<10}{'label':<32}{'ms/img':<10}{'10min':<8}{'30min':<8}{'60min':<8}")
    for r in results:
        if r["status"] != "ok":
            print(f"{r['condition']:<10}{r['label']:<32}-- skipped: {r['reason']}")
            continue
        b = r["budget_images"]
        print(f"{r['condition']:<10}{r['label']:<32}{r['per_image_sec'] * 1000:<10.1f}"
              f"{b['10min']:<8}{b['30min']:<8}{b['60min']:<8}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
