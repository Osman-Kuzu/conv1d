"""conv1d

A sliding weighted sum is the whole of a 1D convolution. conv1d is valid mode, no padding.

Standard library only. No network calls.
"""
def conv1d(signal, kernel):
    if not signal or not kernel or len(kernel) > len(signal):
        raise ValueError("shape")
    n = len(signal) - len(kernel) + 1
    out = []
    for i in range(n):
        out.append(sum(signal[i + j] * kernel[j] for j in range(len(kernel))))
    return out

def main():
    print(conv1d([1.0, 2.0, 3.0], [1.0, 1.0]))


if __name__ == "__main__":
    main()
