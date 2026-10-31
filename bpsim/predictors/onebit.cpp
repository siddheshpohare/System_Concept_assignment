// onebit.cpp — Part A: a table of last outcomes, indexed by low-order PC bits.
//
// Keep ALL state in storage.h objects declared as members below (Register,
// Table, DirectMappedCache, SetAssocCache). No other member variables, statics,
// globals, containers, or heap allocation. Sizes are your choice; bpsim counts
// the bits and the total must stay within 64 Kbit (check with ./bpsim -s onebit).
#include "predictor.h"

class OneBitPredictor : public BranchPredictor {
  static constexpr unsigned INDEX_BITS = 16;
  static constexpr uint64_t TABLE_SIZE = 1u << INDEX_BITS;
  static constexpr uint64_t INDEX_MASK = TABLE_SIZE - 1;
  Table last_outcomes_{TABLE_SIZE, 1, 1, Unsigned, "last_outcomes"};

 public:
  bool predict(uint64_t pc) override {
    uint64_t idx = (pc >> 2) & INDEX_MASK;
    return last_outcomes_.get(idx) != 0;
  }

  void update(uint64_t pc, bool taken) override {
    uint64_t idx = (pc >> 2) & INDEX_MASK;
    last_outcomes_.set(idx, taken ? 1 : 0);
  }
};

REGISTER_PREDICTOR("onebit", OneBitPredictor);
