
# Branch Predictor (`mine`)

## Overview

This submission implements a hybrid branch predictor named `mine`. It combines four components:

1. **Run-length Predictor** – Learns the lengths of consecutive taken and not-taken runs for individual branches. It supports fixed run lengths and changing run lengths.
2. **Base Predictor** – Uses a table of 2-bit saturating counters indexed using the branch PC and the most recent global outcome.
3. **Perceptron Predictor** – Uses 32 bits of history, combining 24 bits of global history with 8 bits of history associated with a PC-derived region.
4. **Selector** – Learns whether the base predictor or perceptron is more reliable for a given PC.

The run-length predictor is used when its prediction is sufficiently confident and trusted. Otherwise, the selector chooses between the base predictor and perceptron.

## Predictor Architecture

### 1. Run-length Predictor

The run-length table is a 4-way set-associative table with 48 sets.

Each entry stores:
- Current run direction and length.
- Last completed run lengths for taken and not-taken outcomes.
- Run-length stride information.
- Confidence and mode bits.
- A trust counter.

It can learn either a repeated run length or a run length that changes by a consistent stride.

The predictor is used only when its confidence and trust conditions are satisfied. Otherwise, prediction falls back to the base/perceptron combination.

### 2. Base Predictor

The base predictor contains 17,072 2-bit saturating counters.

Its index combines the branch PC (shifted by two bits) with the latest global outcome bit.

Each counter has four states:
- Strongly Not Taken
- Weakly Not Taken
- Weakly Taken
- Strongly Taken

### 3. Perceptron Predictor

The perceptron table has 44 rows. Each row contains 33 signed 8-bit weights:

- 32 weights correspond to history bits.
- 1 weight is the bias.

The 32-bit input history consists of:
- 8 bits from a PC-derived regional history.
- 24 bits from global history.

The perceptron computes a weighted sum and predicts taken when the sum is non-negative.

Training adjusts the weights when the prediction is incorrect or when the prediction confidence is below the configured threshold.

### 4. Selector

The selector contains 5,000 2-bit counters.

It is indexed by the branch PC and chooses between the base predictor and perceptron.

The selector is trained only when the two predictors disagree. It moves toward the component that predicted the actual outcome correctly.

## Storage Usage

| Component | Calculation | Storage (bits) |
|---|---:|---:|
| Global History | 32 | 32 |
| Regional Histories | 8 × 8 | 64 |
| Perceptron Weights | 44 × 33 × 8 | 11,616 |
| Base Table | 17,072 × 2 | 34,144 |
| Selector | 5,000 × 2 | 10,000 |
| Run-length Table | 48 × 4 × (8 + 41 + 1) | 9,600 |
| **Total** | | **65,456** |

**Storage Limit:** 65,536 bits (64 Kbits)

**Remaining Storage:** 80 bits

## Build and Run

Run these commands from the assignment's simulator directory.

### Build

```bash
make
```

### Check Storage Usage

```bash
./bpsim -s mine
```

### Run on a Single Trace

```bash
./bpsim -p mine path/to/trace.out
```

### Run on Multiple Traces

```bash
./bpsim -p mine path/to/traces/*.out
```

### Run Assignment Checks

```bash
make check
```

## Interface

The predictor implements the supplied `BranchPredictor` interface:

```cpp
bool predict(uint64_t pc) override;
void update(uint64_t pc, bool taken) override;
```

- `predict()` returns the predicted branch direction before the actual outcome is known.
- `update()` receives the actual outcome for that same branch.

The supplied `predictor.h` and registration mechanism are left unchanged.

### Registration

```cpp
REGISTER_PREDICTOR("mine", MyPredictor);
```

## Notes

- Predictor state is stored using the assignment's provided storage abstractions: `Register`, `Table`, and `SetAssocCache`.
- PC-derived indexing is a hashing/indexing scheme; it does not guarantee that each table entry corresponds to one unique static branch.
- Performance on provided traces does not guarantee performance on hidden evaluation traces.
- The implementation is designed to stay within the 64-Kbit storage budget.
