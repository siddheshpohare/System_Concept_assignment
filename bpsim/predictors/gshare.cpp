// gshare.cpp — Part A: global history XOR PC indexes a table of 2-bit counters.
//
// Keep ALL state in storage.h objects declared as members below (Register,
// Table, DirectMappedCache, SetAssocCache). No other member variables, statics,
// globals, containers, or heap allocation. Sizes are your choice; bpsim counts
// the bits and the total must stay within 64 Kbit (check with ./bpsim -s gshare).#include "predictor.h"
// ... within 64 Kbit (check with ./bpsim -s gshare).
#include "predictor.h"
#include "storage.h"

class GsharePredictor : public BranchPredictor {
 public:
  static constexpr unsigned HISTORY_BITS = 14;
  static constexpr uint64_t TABLE_SIZE = 1ull << HISTORY_BITS;

  GsharePredictor()
      : ghr_(HISTORY_BITS, 0, Unsigned, "ghr"),
        pht_(TABLE_SIZE, 2, 2, Unsigned, "pht") {}

  bool predict(uint64_t pc) override {
    return pht_.get(index(pc)) >= 2;
  }

  void update(uint64_t pc, bool taken) override {
    const uint64_t idx = index(pc);
    if (taken) {
      pht_.inc(idx);
    } else {
      pht_.dec(idx);
    }
    ghr_.shiftIn(taken);
  }

 private:
  static constexpr uint64_t INDEX_MASK = TABLE_SIZE - 1;
  Register ghr_;
  Table pht_;

  uint64_t index(uint64_t pc) const {
    return (pc ^ static_cast<uint64_t>(ghr_.get())) & INDEX_MASK;
  }
};

REGISTER_PREDICTOR("gshare", GsharePredictor);
