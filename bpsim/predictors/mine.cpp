// mine.cpp — Part B: your own predictor (perceptron, loop, TAGE-style, or a new idea).
//
// Keep ALL state in storage.h objects declared as members below (Register,
// Table, DirectMappedCache, SetAssocCache). No other member variables, statics,
// globals, containers, or heap allocation. Sizes are your choice; bpsim counts
    // mine.cpp — Part B: dual-history perceptron with chooser + loop predictor.
#include "predictor.h"

class MyPredictor : public BranchPredictor {
  static constexpr unsigned ROW_BITS = 6;
  static constexpr uint64_t ROWS = 1ull << ROW_BITS;
  static constexpr unsigned SHORT_HISTORY_BITS = 32;
  static constexpr unsigned LONG_HISTORY_BITS = 64;
  static constexpr uint64_t SHORT_WEIGHTS_PER_ROW = SHORT_HISTORY_BITS + 1;
  static constexpr uint64_t LONG_WEIGHTS_PER_ROW = LONG_HISTORY_BITS + 1;
  static constexpr int SHORT_THRESHOLD = 76;
  static constexpr int LONG_THRESHOLD = 138;
  static constexpr unsigned BIMODAL_BITS = 12;
  static constexpr uint64_t BIMODAL_SIZE = 1ull << BIMODAL_BITS;
  static constexpr uint64_t BIMODAL_MASK = BIMODAL_SIZE - 1;
  static constexpr int BIMODAL_FALLBACK_CUTOFF = 24;

  // Loop entry data: confidence(2) | learned trip count(16) | current count(16).
  static constexpr unsigned LOOP_INDEX_BITS = 7;
  static constexpr uint64_t LOOP_ENTRIES = 1ull << LOOP_INDEX_BITS;
  static constexpr uint64_t LOOP_INDEX_MASK = LOOP_ENTRIES - 1;
  static constexpr uint64_t COUNT_MASK = 0xffffull;
  static constexpr unsigned TRIP_SHIFT = 16;
  static constexpr unsigned CONF_SHIFT = 32;

  Register short_history_{SHORT_HISTORY_BITS, 0, Unsigned, "short_history"};
  Register long_history_{LONG_HISTORY_BITS, 0, Unsigned, "long_history"};
  Table short_weights_{ROWS * SHORT_WEIGHTS_PER_ROW, 8, 0, Signed, "short_weights"};
  Table long_weights_{ROWS * LONG_WEIGHTS_PER_ROW, 8, 0, Signed, "long_weights"};
  Table chooser_{ROWS, 2, 1, Unsigned, "chooser"};
  Table bimodal_{BIMODAL_SIZE, 2, 1, Unsigned, "bimodal"};
  DirectMappedCache loop_table_{LOOP_ENTRIES, 16, 34, Unsigned, "loop_table"};

  uint64_t rowIndex(uint64_t pc) const { return (pc >> 2) & (ROWS - 1); }
  uint64_t loopIndex(uint64_t pc) const { return (pc >> 2) & LOOP_INDEX_MASK; }
  uint64_t bimodalIndex(uint64_t pc) const { return (pc >> 2) & BIMODAL_MASK; }
  uint64_t loopTag(uint64_t pc) const {
    return (pc >> (2 + LOOP_INDEX_BITS)) & 0xffffull;
  }

  int score(const Table& weights, uint64_t history, uint64_t row,
            unsigned history_bits, uint64_t weights_per_row) const {
    const uint64_t base = row * weights_per_row;
    int sum = static_cast<int>(weights.get(base + history_bits));
    for (unsigned i = 0; i < history_bits; ++i) {
      const int x = ((history >> i) & 1ull) ? 1 : -1;
      sum += static_cast<int>(weights.get(base + i)) * x;
    }
    return sum;
  }

  void train(Table& weights, uint64_t history, uint64_t row,
             unsigned history_bits, uint64_t weights_per_row,
             int threshold, bool taken, int y) {
    const bool prediction = (y >= 0);
    const int magnitude = (y >= 0) ? y : -y;
    if (prediction == taken && magnitude > threshold) return;
    const int target = taken ? 1 : -1;
    const uint64_t base = row * weights_per_row;
    for (unsigned i = 0; i < history_bits; ++i) {
      const int x = ((history >> i) & 1ull) ? 1 : -1;
      if (target * x > 0) weights.inc(base + i);
      else weights.dec(base + i);
    }
    if (taken) weights.inc(base + history_bits);
    else weights.dec(base + history_bits);
  }

  bool loopPredict(uint64_t pc, bool& confident) const {
    const uint64_t idx = loopIndex(pc);
    confident = false;
    if (!loop_table_.hit(idx, loopTag(pc))) return false;
    const uint64_t data = static_cast<uint64_t>(loop_table_.read(idx));
    const uint64_t current = data & COUNT_MASK;
    const uint64_t trip = (data >> TRIP_SHIFT) & COUNT_MASK;
    const uint64_t confidence = (data >> CONF_SHIFT) & 3ull;
    if (trip < 2 || confidence < 3) return false;
    confident = true;
    return current < trip;
  }

  void updateLoop(uint64_t pc, bool taken) {
    const uint64_t idx = loopIndex(pc);
    const uint64_t tag = loopTag(pc);
    if (!loop_table_.hit(idx, tag)) {
      loop_table_.insert(idx, tag, taken ? 1 : 0);
      return;
    }

    const uint64_t old_data = static_cast<uint64_t>(loop_table_.read(idx));
    uint64_t current = old_data & COUNT_MASK;
    uint64_t trip = (old_data >> TRIP_SHIFT) & COUNT_MASK;
    uint64_t confidence = (old_data >> CONF_SHIFT) & 3ull;

    if (taken) {
      if (trip != 0 && confidence >= 2 && current >= trip) --confidence;
      if (current < COUNT_MASK) ++current;
    } else {
      const uint64_t observed_trip = current;
      if (observed_trip != 0) {
        if (trip == observed_trip) {
          if (confidence < 3) ++confidence;
        } else if (trip == 0) {
          trip = observed_trip;
          confidence = 1;
        } else {
          if (confidence > 0) --confidence;
          if (confidence == 0) {
            trip = observed_trip;
            confidence = 1;
          }
        }
      }
      current = 0;
    }

    const uint64_t new_data = current | (trip << TRIP_SHIFT) |
                              (confidence << CONF_SHIFT);
    loop_table_.write(idx, static_cast<int64_t>(new_data));
  }

 public:
  bool predict(uint64_t pc) override {
    bool loop_confident = false;
    const bool loop_prediction = loopPredict(pc, loop_confident);
    if (loop_confident) return loop_prediction;

    const uint64_t row = rowIndex(pc);
    const int short_score = score(short_weights_, static_cast<uint64_t>(short_history_.get()),
                                  row, SHORT_HISTORY_BITS, SHORT_WEIGHTS_PER_ROW);
    const int long_score = score(long_weights_, static_cast<uint64_t>(long_history_.get()),
                                 row, LONG_HISTORY_BITS, LONG_WEIGHTS_PER_ROW);
    const int selected_score = chooser_.get(row) >= 2 ? long_score : short_score;
    const int magnitude = selected_score >= 0 ? selected_score : -selected_score;
    if (magnitude < BIMODAL_FALLBACK_CUTOFF)
      return bimodal_.get(bimodalIndex(pc)) >= 2;
    return selected_score >= 0;
  }

  void update(uint64_t pc, bool taken) override {
    const uint64_t row = rowIndex(pc);
    const uint64_t short_history = static_cast<uint64_t>(short_history_.get());
    const uint64_t long_history = static_cast<uint64_t>(long_history_.get());
    const int short_score = score(short_weights_, short_history, row,
                                  SHORT_HISTORY_BITS, SHORT_WEIGHTS_PER_ROW);
    const int long_score = score(long_weights_, long_history, row,
                                 LONG_HISTORY_BITS, LONG_WEIGHTS_PER_ROW);
    const bool short_prediction = short_score >= 0;
    const bool long_prediction = long_score >= 0;

    train(short_weights_, short_history, row, SHORT_HISTORY_BITS,
          SHORT_WEIGHTS_PER_ROW, SHORT_THRESHOLD, taken, short_score);
    train(long_weights_, long_history, row, LONG_HISTORY_BITS,
          LONG_WEIGHTS_PER_ROW, LONG_THRESHOLD, taken, long_score);

    if (short_prediction != long_prediction) {
      if (short_prediction == taken) chooser_.dec(row);
      else chooser_.inc(row);
    }

    const uint64_t bidx = bimodalIndex(pc);
    if (taken) bimodal_.inc(bidx);
    else bimodal_.dec(bidx);

    updateLoop(pc, taken);
    short_history_.shiftIn(taken);
    long_history_.shiftIn(taken);
  }
};

REGISTER_PREDICTOR("mine", MyPredictor);
