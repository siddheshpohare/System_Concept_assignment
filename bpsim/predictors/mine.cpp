// mine.cpp — Part B: your own predictor (perceptron, loop, TAGE-style, or a new idea).
//
// Keep ALL state in storage.h objects declared as members below (Register,
// Table, DirectMappedCache, SetAssocCache). No other member variables, statics,
// globals, containers, or heap allocation. Sizes are your choice; bpsim counts
// the bits and the total must stay within 64 Kbit (check with ./bpsim -s mine).
#include "predictor.h"

class MyPredictor : public BranchPredictor {
  static constexpr unsigned HISTORY_BITS = 32;
  static constexpr unsigned ROW_BITS = 6;
  static constexpr uint64_t ROWS = 1ull << ROW_BITS;
  static constexpr uint64_t WEIGHTS_PER_ROW = HISTORY_BITS + 1; // + bias
  static constexpr int TRAIN_THRESHOLD = 76; // about 1.93 * 32 + 14

  Register history_{HISTORY_BITS, 0, Unsigned, "history"};
  Table weights_{ROWS * WEIGHTS_PER_ROW, 8, 0, Signed, "weights"};

  uint64_t rowIndex(uint64_t pc) const {
    // Branch PCs are instruction-aligned, so ignore the two lowest bits.
    return (pc >> 2) & (ROWS - 1);
  }

  int score(uint64_t row) const {
    const uint64_t history = static_cast<uint64_t>(history_.get());
    const uint64_t base = row * WEIGHTS_PER_ROW;

    // The final weight in each row is the bias.
    int sum = static_cast<int>(weights_.get(base + HISTORY_BITS));

    for (unsigned i = 0; i < HISTORY_BITS; ++i) {
      const int x = ((history >> i) & 1ull) ? 1 : -1;
      const int w = static_cast<int>(weights_.get(base + i));
      sum += w * x;
    }
    return sum;
  }

 public:
  bool predict(uint64_t pc) override {
    return score(rowIndex(pc)) >= 0;
  }

  void update(uint64_t pc, bool taken) override {
    const uint64_t row = rowIndex(pc);
    const int y = score(row); // use history from before this branch's outcome
    const bool prediction = (y >= 0);
    const int target = taken ? 1 : -1;

    // Train if wrong, or if the prediction was not confident enough.
    const int magnitude = (y >= 0) ? y : -y;
    if (prediction != taken || magnitude <= TRAIN_THRESHOLD) {
      const uint64_t history = static_cast<uint64_t>(history_.get());
      const uint64_t base = row * WEIGHTS_PER_ROW;

      for (unsigned i = 0; i < HISTORY_BITS; ++i) {
        const int x = ((history >> i) & 1ull) ? 1 : -1;
        // w[i] += target * x; Table::inc/dec saturate at 8-bit limits.
        if (target * x > 0) {
          weights_.inc(base + i);
        } else {
          weights_.dec(base + i);
        }
      }

      // Bias is updated in the direction of the actual outcome.
      if (taken) {
        weights_.inc(base + HISTORY_BITS);
      } else {
        weights_.dec(base + HISTORY_BITS);
      }
    }

    // Add the actual outcome only after training on the old history.
    history_.shiftIn(taken);
  }
};

REGISTER_PREDICTOR("mine", MyPredictor);

