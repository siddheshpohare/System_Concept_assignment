#include "predictor.h"

class MyPredictor : public BranchPredictor {
  // perceptron stuff
  static constexpr uint64_t ROWS = 44;
  static constexpr unsigned HISTORY_BITS = 32;
  static constexpr uint64_t WEIGHTS_PER_ROW = HISTORY_BITS + 1;
  static constexpr unsigned WEIGHT_BITS = 8;
  static constexpr int THRESHOLD = 170;

  static constexpr unsigned REGION_BITS = 3;
  static constexpr unsigned REGION_COUNT = 1u << REGION_BITS;
  static constexpr unsigned REGION_HISTORY_BITS = 8;
  static constexpr uint64_t REGION_HISTORY_MASK = (1ull << REGION_HISTORY_BITS) - 1;
  static constexpr uint64_t GLOBAL_PART_MASK =
      (1ull << (HISTORY_BITS - REGION_HISTORY_BITS)) - 1;

  // base table + selector
  static constexpr uint64_t BASE_ENTRIES = 17072;
  static constexpr uint64_t SELECTOR_ENTRIES = 5000;

  // run length predictor
  // entry layout:
  //   bit 0      current run direction
  //   bits 1-8   current run length
  //   taken:     len 9-16, stride 17-20, conf 21-22, mode 23
  //   not taken: len 24-31, stride 32-35, conf 36-37, mode 38
  //   bits 39-40 trust
  static constexpr uint64_t RL_SETS = 48;
  static constexpr unsigned RL_WAYS = 4;
  static constexpr unsigned RL_TAG_BITS = 8;
  static constexpr uint64_t RL_TAG_MASK = (1ull << RL_TAG_BITS) - 1;
  static constexpr unsigned RL_DATA_BITS = 41;
  static constexpr uint64_t RL_LEN_MAX = 255;
  static constexpr uint64_t RL_CONF_MAX = 3;
  static constexpr uint64_t RL_CONF_USE = 1;
  static constexpr uint64_t RL_CONF_PROTECT = 2;
  static constexpr uint64_t RL_HYST_MIN = 3;
  static constexpr uint64_t RL_TRUST_MAX = 3;
  static constexpr uint64_t RL_TRUST_USE = 3;

  Register history_{HISTORY_BITS, 0, Unsigned, "history"};
  Table regional_histories_{
      REGION_COUNT, REGION_HISTORY_BITS, 0, Unsigned, "regional_histories"};
  Table weights_{
      ROWS * WEIGHTS_PER_ROW, WEIGHT_BITS, 0, Signed, "weights"};
  Table base_{BASE_ENTRIES, 2, 1, Unsigned, "base"};
  Table selector_{SELECTOR_ENTRIES, 2, 2, Unsigned, "selector"};
  SetAssocCache run_table_{
      RL_SETS, RL_WAYS, RL_TAG_BITS, RL_DATA_BITS, Manual, Unsigned, "run_table"};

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

  // mix region history into the low bits, global on top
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

  static uint64_t getField(uint64_t data, unsigned shift, unsigned bits) {
    return (data >> shift) & ((1ull << bits) - 1);
  }
  static uint64_t setField(uint64_t data, unsigned shift, unsigned bits, uint64_t v) {
    const uint64_t mask = ((1ull << bits) - 1) << shift;
    return (data & ~mask) | ((v << shift) & mask);
  }
  static unsigned groupShift(bool taken) { return taken ? 9 : 24; }

  // hash works for both aligned and unaligned pcs
  static uint64_t hashPc(uint64_t pc) {
    return (pc * 0x9E3779B97F4A7C15ull) >> 32;
  }
  uint64_t rlSet(uint64_t pc) const { return hashPc(pc) % RL_SETS; }
  uint64_t rlTag(uint64_t pc) const { return (hashPc(pc) / RL_SETS) & RL_TAG_MASK; }

  // what does the run state say about the next outcome
  static bool evaluateRun(uint64_t data, bool& valid) {
    valid = false;
    const bool dir = getField(data, 0, 1) != 0;
    const uint64_t cur = getField(data, 1, 8);
    const unsigned g = groupShift(dir);
    const int len = static_cast<int>(getField(data, g, 8));
    const int stride = static_cast<int>(getField(data, g + 8, 4)) - 8;
    const uint64_t conf = getField(data, g + 12, 2);
    const bool stride_mode = getField(data, g + 14, 1) != 0;
    const int expected = stride_mode ? len + stride : len;
    if (conf < RL_CONF_USE || expected < 1) return dir;
    // saturated means "longer than we can count", give up
    if (len >= static_cast<int>(RL_LEN_MAX) || cur >= RL_LEN_MAX) return dir;
    // overshot, this run is weird, let someone else handle it
    if (static_cast<int>(cur) > expected) return dir;

    valid = true;
    // flip when the run hits its expected length
    return (static_cast<int>(cur) == expected) ? !dir : dir;
  }

  bool runPredict(uint64_t pc, bool& confident) const {
    confident = false;
    const uint64_t set = rlSet(pc);
    const int way = run_table_.lookup(set, rlTag(pc));
    if (way < 0) return false;

    const uint64_t data = static_cast<uint64_t>(run_table_.read(set, way));
    bool valid = false;
    const bool prediction = evaluateRun(data, valid);
    if (!valid || getField(data, 39, 2) < RL_TRUST_USE) return false;

    confident = true;
    return prediction;
  }

  void allocateRun(uint64_t pc, bool taken, bool base_pred) {
    if (base_pred == taken) return;  // only grab branches the base misses

    const uint64_t set = rlSet(pc);
    int victim = -1;
    uint64_t lowest = RL_CONF_MAX + 1;
    for (unsigned w = 0; w < RL_WAYS; ++w) {
      if (!run_table_.valid(set, w)) {
        victim = static_cast<int>(w);
        lowest = 0;
        break;
      }
      const uint64_t data = static_cast<uint64_t>(run_table_.read(set, w));
      const uint64_t c1 = getField(data, groupShift(true) + 12, 2);
      const uint64_t c0 = getField(data, groupShift(false) + 12, 2);
      const uint64_t score = c1 > c0 ? c1 : c0;
      if (score < lowest) {
        lowest = score;
        victim = static_cast<int>(w);
      }
    }
    if (victim < 0) return;
    // dont evict entries that look confident
    if (run_table_.valid(set, victim) && lowest >= RL_CONF_PROTECT) return;

    // fresh entry: run is just this one outcome
    uint64_t data = 0;
    data = setField(data, 0, 1, taken ? 1 : 0);
    data = setField(data, 1, 8, 1);
    data = setField(data, groupShift(true) + 8, 4, 8);
    data = setField(data, groupShift(false) + 8, 4, 8);
    data = setField(data, 39, 2, RL_TRUST_MAX);
    run_table_.insertAt(set, victim, rlTag(pc), static_cast<int64_t>(data));
  }

  void updateRun(uint64_t pc, bool taken, bool base_pred) {
    const uint64_t set = rlSet(pc);
    const int way = run_table_.lookup(set, rlTag(pc));
    if (way < 0) {
      allocateRun(pc, taken, base_pred);
      return;
    }

    uint64_t data = static_cast<uint64_t>(run_table_.read(set, way));
    const bool dir = getField(data, 0, 1) != 0;
    uint64_t cur = getField(data, 1, 8);

    // bump trust if the prediction was right, reset on miss
    {
      bool valid = false;
      const bool prediction = evaluateRun(data, valid);
      if (valid) {
        uint64_t trust = getField(data, 39, 2);
        trust = (prediction == taken) ? (trust < RL_TRUST_MAX ? trust + 1 : trust) : 0;
        data = setField(data, 39, 2, trust);
      }
    }

    if (taken == dir) {
      if (cur < RL_LEN_MAX) ++cur;
      data = setField(data, 1, 8, cur);
    } else {
      // run just ended, learn its length
      const unsigned g = groupShift(dir);
      const int old_len = static_cast<int>(getField(data, g, 8));
      const int old_stride = static_cast<int>(getField(data, g + 8, 4)) - 8;
      uint64_t conf = getField(data, g + 12, 2);
      uint64_t mode = getField(data, g + 14, 1);

      const int len_now = static_cast<int>(cur);
      const bool same_ok = (len_now == old_len);
      const bool stride_ok = (old_stride != 0 && len_now == old_len + old_stride);
      if (cur >= RL_LEN_MAX) {
        conf = 0;
      } else if (same_ok) {
        if (conf < RL_CONF_MAX) ++conf;
        mode = 0;
      } else if (stride_ok) {
        if (conf < RL_CONF_MAX) ++conf;
        mode = 1;
      } else if (conf >= RL_HYST_MIN) {
        // stable branch changed once, probably a fluke
        conf = 1;
        mode = 0;
      } else {
        conf = 0;
      }

      int stride = len_now - old_len;
      if (stride < -8 || stride > 7) stride = 0;

      data = setField(data, g, 8, cur);
      data = setField(data, g + 8, 4, static_cast<uint64_t>(stride + 8));
      data = setField(data, g + 12, 2, conf);
      data = setField(data, g + 14, 1, mode);
      data = setField(data, 0, 1, taken ? 1 : 0);
      data = setField(data, 1, 8, 1);
    }
    run_table_.write(set, way, static_cast<int64_t>(data));
  }

 public:
  bool predict(uint64_t pc) override {
    bool run_confident = false;
    const bool run_prediction = runPredict(pc, run_confident);
    if (run_confident) return run_prediction;

    const bool base_prediction = base_.get(baseIndex(pc)) >= 2;
    const bool perceptron_prediction =
        score(perceptronHistory(pc), rowIndex(pc)) >= 0;

    return selector_.get(selectorIndex(pc)) >= 2 ? perceptron_prediction
                                                  : base_prediction;
  }

  void update(uint64_t pc, bool taken) override {
    const uint64_t row = rowIndex(pc);
    const uint64_t history = perceptronHistory(pc);  // history as it was at predict time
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

    // train the selector only when the two disagree
    if (perceptron_prediction != base_prediction) {
      if (perceptron_prediction == taken) {
        selector_.inc(selectorIndex(pc));
      } else {
        selector_.dec(selectorIndex(pc));
      }
    }

    updateRun(pc, taken, base_prediction);
    updateRegionalHistory(pc, taken);
    history_.shiftIn(taken);  // always last
  }
};

REGISTER_PREDICTOR("mine", MyPredictor);