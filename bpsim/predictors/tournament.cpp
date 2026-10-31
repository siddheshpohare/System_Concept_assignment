// tournament.cpp — Part A: local + global predictors; 2-bit chooser counters pick one.
//
// Keep ALL state in storage.h objects declared as members below (Register,
// Table, DirectMappedCache, SetAssocCache). No other member variables, statics,
// globals, containers, or heap allocation. Sizes are your choice; bpsim counts
// the bits and the total must stay within 64 Kbit (check with ./bpsim -s tournament).
#include "predictor.h"

class TournamentPredictor : public BranchPredictor {

  static constexpr unsigned PC_BITS = 10;
  static constexpr unsigned HISTORY_BITS = 10;

  static constexpr uint64_t PC_SIZE = 1ull << PC_BITS;
  static constexpr uint64_t HISTORY_SIZE = 1ull << HISTORY_BITS;

  static constexpr uint64_t PC_MASK = PC_SIZE - 1;
  static constexpr uint64_t HISTORY_MASK = HISTORY_SIZE - 1;

  Table local_history_{
      PC_SIZE, HISTORY_BITS, 0, Unsigned, "local_history"
  };

  Table local_pht_{
      HISTORY_SIZE, 2, 1, Unsigned, "local_pht"
  };

  Register global_history_{
      HISTORY_BITS, 0, Unsigned, "global_history"
  };

  Table global_pht_{
      HISTORY_SIZE, 2, 1, Unsigned, "global_pht"
  };

  Table chooser_{
      PC_SIZE, 2, 1, Unsigned, "chooser"
  };

 public:

  bool predict(uint64_t pc) override {

    const uint64_t pc_idx = (pc >> 2) & PC_MASK;

    const uint64_t local_hist =
        static_cast<uint64_t>(local_history_.get(pc_idx));

    const uint64_t local_idx = local_hist & HISTORY_MASK;

    const uint64_t global_idx =
        static_cast<uint64_t>(global_history_.get()) & HISTORY_MASK;

    const bool local_prediction =
        local_pht_.get(local_idx) >= 2;

    const bool global_prediction =
        global_pht_.get(global_idx) >= 2;

    const bool use_global =
        chooser_.get(pc_idx) >= 2;

    return use_global
        ? global_prediction
        : local_prediction;
  }

  void update(uint64_t pc, bool taken) override {

    const uint64_t pc_idx = (pc >> 2) & PC_MASK;

    const uint64_t local_hist =
        static_cast<uint64_t>(local_history_.get(pc_idx));

    const uint64_t local_idx = local_hist & HISTORY_MASK;

    const uint64_t global_idx =
        static_cast<uint64_t>(global_history_.get()) & HISTORY_MASK;

    // Get both predictions BEFORE updating their counters.
    const bool local_prediction =
        local_pht_.get(local_idx) >= 2;

    const bool global_prediction =
        global_pht_.get(global_idx) >= 2;

    // Train local and global predictors.
    if (taken) {
      local_pht_.inc(local_idx);
      global_pht_.inc(global_idx);
    } else {
      local_pht_.dec(local_idx);
      global_pht_.dec(global_idx);
    }

    // Train chooser only when predictions disagree.
    if (local_prediction != global_prediction) {

      if (local_prediction == taken) {
        chooser_.dec(pc_idx);
      } else {
        chooser_.inc(pc_idx);
      }
    }

    // Update local history.
    const uint64_t next_local_hist =
        ((local_hist << 1) | (taken ? 1ull : 0ull))
        & HISTORY_MASK;

    local_history_.set(
        pc_idx,
        static_cast<int64_t>(next_local_hist)
    );

    // Update global history.
    global_history_.shiftIn(taken);
  }
};

REGISTER_PREDICTOR("tournament", TournamentPredictor);
