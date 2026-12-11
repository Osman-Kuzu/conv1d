"""conv1d

A sliding weighted sum is the whole of a 1D convolution. conv1d is valid mode, no padding.

Standard library only. No network calls.
"""
import sys

def conv1d(signal, kernel, stride=1):
    if not signal or not kernel or len(kernel) > len(signal):
        raise ValueError("shape")
    if stride < 1:
        raise ValueError("stride")
    n = (len(signal) - len(kernel)) // stride + 1
    out = []
    for i in range(n):
        start = i * stride
        out.append(sum(signal[start + j] * kernel[j] for j in range(len(kernel))))
    return out

def main():
    if len(sys.argv) > 1:
        try:
            signal = [float(p) for p in sys.argv[1].split(",")]
            kernel = [float(p) for p in sys.argv[2].split(",")]
            print(conv1d(signal, kernel))
        except (ValueError, IndexError):
            sys.stderr.write("usage: python conv1d.py SIGNAL KERNEL\n")
            raise SystemExit(2)
        return

    print(conv1d([1.0, 2.0, 3.0], [1.0, 1.0]))



if __name__ == "__main__":
    main()
