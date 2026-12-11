# conv1d

1D convolution, valid mode. No padding, so the output is shorter than the signal by `len(kernel) - 1`.

```python
import conv1d

conv1d.conv1d([1.0, 2.0, 3.0], [1.0, 1.0])  # [3.0, 5.0]
```

`python conv1d.py` prints:

```
[3.0, 5.0]
```

## What it does

At each position `i` the result is `sum(signal[i+j] * kernel[j])`. The kernel is not flipped. If you wanted the flipped form, reverse the kernel before you pass it.

An empty signal, an empty kernel, or a kernel longer than the signal raises `ValueError("shape")`.

## Run the tests

```
python -m unittest test_conv1d.py
```

## Limits

Stride is 1. There is no same-mode padding. Both are unchecked in `ROADMAP.md`. Standard library only.

MIT.
## Arguments

```
python conv1d.py 1,2,3 1,1
```

```
[3.0, 5.0]
```

The first argument is the signal, the second is the kernel. No arguments still prints the example above.

`stride` defaults to 1. `conv1d([1, 2, 3, 4], [1, 1], stride=2)` is `[3.0, 7.0]`.
