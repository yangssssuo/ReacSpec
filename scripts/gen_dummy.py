import argparse
import numpy as np


def generate(samples: int, input_len: int, target_len: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(samples, input_len))
    # 合成目标：复制输入的后半段并加噪声，避免巨大权重矩阵
    base = x[:, input_len - target_len :]
    noise = rng.normal(scale=0.1, size=base.shape)
    y = base * 0.8 + noise
    return np.concatenate([x, y], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="demo.npy", help="输出文件名")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--input-len", type=int, default=8000)
    parser.add_argument("--target-len", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    arr = generate(args.samples, args.input_len, args.target_len, args.seed)
    np.save(args.out, arr)
    print(f"Saved dummy data to {args.out}, shape={arr.shape}")


if __name__ == "__main__":
    main()
