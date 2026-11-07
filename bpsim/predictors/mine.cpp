// mine.cpp — Part B: your own predictor (perceptron, loop, TAGE-style, or a new idea).
//
// Keep ALL state in storage.h objects declared as members below (Register,
// Table, DirectMappedCache, SetAssocCache). No other member variables, statics,
// globals, containers, or heap allocation. Sizes are your choice; bpsim counts
    // mine.cpp — Part B: dual-history perceptron with chooser + loop predictor.
// mine.cpp -- Part B: base table + perceptron specialist + loop predictor,
// arbitrated by a learned per-PC selector.
//
// Idea
// ----
// No single predictor is best for every branch, and 64 Kbit is far too small to
// give every static branch rich state. So the budget is split by *role*:
//
//   1. Loop predictor  - a small tagged table that learns fixed trip counts and
//                        predicts loop exits exactly. Entries are only allocated
//                        for branches that look like a loop exit, and mature
//                        entries are protected from eviction, so non-loop
//                        branches cannot thrash it.
//   2. Base table      - large, cheap 2-bit counters indexed by PC and the last
//                        global outcome. Cheap enough to cover thousands of
//                        branches, and one history bit is enough to capture
//                        simple branch-to-branch correlation.
//   3. Perceptron      - a few rows with long (32-bit) history, mixing 24 bits of
//                        global history with an 8-bit per-code-region history.
//                        A specialist for branches that need long history.
//   4. Selector        - 2-bit counters indexed by PC, trained only when the base
//                        table and the perceptron disagree, toward whichever was
//                        right. Learns per branch which component to trust.
//
// Prediction:  loop predictor if it is confident, otherwise the selected one of
//              {base, perceptron}.
//
// Storage: 65,456 bits of the 65,536 allowed (check with ./bpsim -s mine).
#include "predictor.h"

class MyPredictor : public BranchPredictor {
  // ---- Perceptron (specialist) ------------------------------------------
  static constexpr uint64_t ROWS = 44;
  static constexpr unsigned HISTORY_BITS = 32;
  static constexpr uint64_t WEIGHTS_PER_ROW = HISTORY_BITS + 1;  // + bias
  static constexpr unsigned WEIGHT_BITS = 8;
  static constexpr int THRESHOLD = 170;

  static constexpr unsigned REGION_BITS = 3;
  static constexpr unsigned REGION_COUNT = 1u << REGION_BITS;
  static constexpr unsigned REGION_HISTORY_BITS = 8;
  static constexpr uint64_t REGION_HISTORY_MASK = (1ull << REGION_HISTORY_BITS) - 1;
  static constexpr uint64_t GLOBAL_PART_MASK =
      (1ull << (HISTORY_BITS - REGION_HISTORY_BITS)) - 1;

  // ---- Base table and selector -------------------------------------------
  static constexpr uint64_t BASE_ENTRIES = 18800;
  static constexpr uint64_t SELECTOR_ENTRIES = 5000;

  // ---- Loop predictor ------------------------------------------------------
  // Entry data = current count | trip count << 6 | confidence << 12.
  static constexpr unsigned LOOP_SET_BITS = 6;
  static constexpr uint64_t LOOP_SETS = 1ull << LOOP_SET_BITS;
  static constexpr unsigned LOOP_WAYS = 4;
  static constexpr unsigned LOOP_TAG_BITS = 8;
  static constexpr uint64_t LOOP_TAG_MASK = (1ull << LOOP_TAG_BITS) - 1;
  static constexpr uint64_t COUNT_MASK = 0x3full;
  static constexpr unsigned TRIP_SHIFT = 6;
  static constexpr unsigned CONF_SHIFT = 12;
  static constexpr uint64_t CONF_MAX = 7;      // 3-bit confidence
  static constexpr uint64_t CONF_USE = 7;      // fully confident before predicting
  static constexpr uint64_t CONF_PROTECT = 4;  // entries at/above this are not evicted

  Register history_{HISTORY_BITS, 0, Unsigned, "history"};
  Table regional_histories_{
      REGION_COUNT, REGION_HISTORY_BITS, 0, Unsigned, "regional_histories"};
  Table weights_{
      ROWS * WEIGHTS_PER_ROW, WEIGHT_BITS, 0, Signed, "weights"};
  Table base_{BASE_ENTRIES, 2, 1, Unsigned, "base"};
  Table selector_{SELECTOR_ENTRIES, 2, 2, Unsigned, "selector"};
  SetAssocCache loop_table_{
      LOOP_SETS, LOOP_WAYS, LOOP_TAG_BITS, 15, Manual, Unsigned, "loop_table"};

  // ---- Indexing ---------------------------------------------------------------
  uint64_t rowIndex(uint64_t pc) const { return (pc >> 2) % ROWS; }

  uint64_t selectorIndex(uint64_t pc) const {
    return (pc >> 2) % SELECTOR_ENTRIES;
  }

  uint64_t baseIndex(uint64_t pc) const {
    const uint64_t last = static_cast<uint64_t>(history_.get()) & 1ull;
    return (((pc >> 2) << 1) | last) % BASE_ENTRIES;
  }

  uint64_t regionIndex(uint64_t pc) const {
    return (pc >> 12) & (REGION_COUNT - 1);
  }

  // Perceptron input: region history in the low bits, global history above it.
  uint64_t perceptronHistory(uint64_t pc) const {
    const uint64_t regional =
        static_cast<uint64_t>(regional_histories_.get(regionIndex(pc)));
    const uint64_t global =
        static_cast<uint64_t>(history_.get()) & GLOBAL_PART_MASK;
    return regional | (global << REGION_HISTORY_BITS);
  }

  void updateRegionalHistory(uint64_t pc, bool taken) {
    const uint64_t region = regionIndex(pc);
    uint64_t local = static_cast<uint64_t>(regional_histories_.get(region));
    local = ((local << 1) | (taken ? 1ull : 0ull)) & REGION_HISTORY_MASK;
    regional_histories_.set(region, static_cast<int64_t>(local));
  }

  // ---- Perceptron ---------------------------------------------------------------
  int score(uint64_t history, uint64_t row) const {
    const uint64_t base = row * WEIGHTS_PER_ROW;
    int sum = static_cast<int>(weights_.get(base + HISTORY_BITS));  // bias
    for (unsigned i = 0; i < HISTORY_BITS; ++i) {
      const int x = ((history >> i) & 1ull) ? 1 : -1;
      sum += static_cast<int>(weights_.get(base + i)) * x;
    }
    return sum;
  }

  void train(uint64_t history, uint64_t row, bool taken, int y) {
    const bool prediction = (y >= 0);
    const int magnitude = (y >= 0) ? y : -y;
    if (prediction == taken && magnitude > THRESHOLD) return;

    const int target = taken ? 1 : -1;
    const uint64_t base = row * WEIGHTS_PER_ROW;
    for (unsigned i = 0; i < HISTORY_BITS; ++i) {
      const int x = ((history >> i) & 1ull) ? 1 : -1;
      if (target * x > 0) {
        weights_.inc(base + i);
      } else {
        weights_.dec(base + i);
      }
    }
    if (taken) {
      weights_.inc(base + HISTORY_BITS);
    } else {
      weights_.dec(base + HISTORY_BITS);
    }
  }

  // ---- Loop predictor -------------------------------------------------------------
  uint64_t loopSet(uint64_t pc) const { return (pc >> 2) & (LOOP_SETS - 1); }

  uint64_t loopTag(uint64_t pc) const {
    return (pc >> (2 + LOOP_SET_BITS)) & LOOP_TAG_MASK;
  }

  bool loopPredict(uint64_t pc, bool& confident) const {
    confident = false;
    const uint64_t set = loopSet(pc);
    const int way = loop_table_.lookup(set, loopTag(pc));
    if (way < 0) return false;

    const uint64_t data = static_cast<uint64_t>(loop_table_.read(set, way));
    const uint64_t current = data & COUNT_MASK;
    const uint64_t trip = (data >> TRIP_SHIFT) & COUNT_MASK;
    const uint64_t confidence = (data >> CONF_SHIFT) & CONF_MAX;
    if (trip < 2 || confidence < CONF_USE) return false;

    confident = true;
    return current < trip;  // taken until the learned trip count is reached
  }

  // Only allocate when the base table predicted taken but the branch was not
  // taken: the signature of a loop exit. Never evict a mature entry.
  void allocateLoop(uint64_t pc, bool taken, bool base_pred) {
    if (!(base_pred && !taken)) return;

    const uint64_t set = loopSet(pc);
    int victim = -1;
    uint64_t lowest = CONF_MAX + 1;
    for (unsigned w = 0; w < LOOP_WAYS; ++w) {
      if (!loop_table_.valid(set, w)) {
        victim = static_cast<int>(w);
        break;
      }
      const uint64_t confidence =
          (static_cast<uint64_t>(loop_table_.read(set, w)) >> CONF_SHIFT) & CONF_MAX;
      if (confidence < lowest) {
        lowest = confidence;
        victim = static_cast<int>(w);
      }
    }
    if (victim < 0) return;
    if (loop_table_.valid(set, victim) && lowest >= CONF_PROTECT) return;
    loop_table_.insertAt(set, victim, loopTag(pc), 0);
  }

  void updateLoop(uint64_t pc, bool taken, bool base_pred) {
    const uint64_t set = loopSet(pc);
    const int way = loop_table_.lookup(set, loopTag(pc));
    if (way < 0) {
      allocateLoop(pc, taken, base_pred);
      return;
    }

    const uint64_t old_data = static_cast<uint64_t>(loop_table_.read(set, way));
    uint64_t current = old_data & COUNT_MASK;
    uint64_t trip = (old_data >> TRIP_SHIFT) & COUNT_MASK;
    uint64_t confidence = (old_data >> CONF_SHIFT) & CONF_MAX;

    if (taken) {
      // Running past the learned trip count weakens confidence.
      if (trip != 0 && confidence >= 2 && current >= trip) --confidence;
      if (current < COUNT_MASK) ++current;
    } else {
      const uint64_t observed_trip = current;
      if (observed_trip != 0) {
        if (trip == observed_trip) {
          if (confidence < CONF_MAX) ++confidence;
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

    loop_table_.write(
        set, way,
        static_cast<int64_t>(current | (trip << TRIP_SHIFT) | (confidence << CONF_SHIFT)));
  }

 public:
  bool predict(uint64_t pc) override {
    bool loop_confident = false;
    const bool loop_prediction = loopPredict(pc, loop_confident);
    if (loop_confident) return loop_prediction;

    const bool base_prediction = base_.get(baseIndex(pc)) >= 2;
    const bool perceptron_prediction =
        score(perceptronHistory(pc), rowIndex(pc)) >= 0;

    return selector_.get(selectorIndex(pc)) >= 2 ? perceptron_prediction
                                                  : base_prediction;
  }

  void update(uint64_t pc, bool taken) override {
    const uint64_t row = rowIndex(pc);
    const uint64_t history = perceptronHistory(pc);  // as seen at prediction time
    const int y = score(history, row);
    const bool perceptron_prediction = (y >= 0);

    const uint64_t base_idx = baseIndex(pc);
    const bool base_prediction = base_.get(base_idx) >= 2;

    train(history, row, taken, y);

    if (taken) {
      base_.inc(base_idx);
    } else {
      base_.dec(base_idx);
    }

    // Train the selector only when the two components disagree.
    if (perceptron_prediction != base_prediction) {
      if (perceptron_prediction == taken) {
        selector_.inc(selectorIndex(pc));
      } else {
        selector_.dec(selectorIndex(pc));
      }
    }

    updateLoop(pc, taken, base_prediction);
    updateRegionalHistory(pc, taken);
    history_.shiftIn(taken);  // only after everything above used the old history
  }
};

REGISTER_PREDICTOR("mine", MyPredictor);