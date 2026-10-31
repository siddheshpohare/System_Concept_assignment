// twobit.cpp — Part A: a table of 2-bit saturating counters, indexed by PC (bimodal).
//
// Keep ALL state in storage.h objects declared as members below (Register,
// Table, DirectMappedCache, SetAssocCache). No other member variables, statics,
// globals, containers, or heap allocation. Sizes are your choice; bpsim counts
// the bits and the total must stay within 64 Kbit (check with ./bpsim -s twobit).
#include "predictor.h"

class TwoBitPredictor : public BranchPredictor {
  
  static constexpr unsigned INDEX_BITS = 15;
  static constexpr uint64_t TABLE_SIZE = 1u << INDEX_BITS;   
  static constexpr uint64_t INDEX_MASK = TABLE_SIZE - 1;
  Table counters_{TABLE_SIZE, 2, 1, Unsigned, "counters"};
 public:
  bool predict(uint64_t pc) override {
    uint64_t idx = (pc >> 2) & INDEX_MASK;
    return counters_.get(idx) >= 2;
  }

  void update(uint64_t pc, bool taken) override {
    uint64_t idx = (pc >> 2) & INDEX_MASK;
    if (taken) {
      counters_.inc(idx);
    } else {
      counters_.dec(idx);
    }
  }
};

REGISTER_PREDICTOR("twobit", TwoBitPredictor);
