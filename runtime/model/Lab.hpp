#pragma once

#include "metal/abi/LatentExperts.h"
#include "model/DraftList.hpp"
#include "model/RouteTrace.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace splash::model {

// A lab request's operations. Each group of 256 is one kind of measurement.
enum class LabOperation : uint32_t {
  // Argument: an ExpertTraceMode. The first one starts the kept list, also with the mode Off.
  SetExpertTrace = 0x101,
  ExpertTotals = 0x102,
  KeptRequests = 0x103,
  // Arguments: the request's id, then the first of its output tokens to list and how many; none for its counters.
  RequestExperts = 0x104,
  ResetExpertTotals = 0x105,
  DraftTotals = 0x201,
  // Argument: the request's id.
  RequestDrafts = 0x202,
};

// Where a step's draft came from: the target's own draft head, a copy of earlier text, or an external draft model.
enum class DraftSource : uint8_t { Head, Lookup, Model };
// Stopped: the model's token ended the reply or its thinking, which ends a check also where the draft had it right.
enum class DraftEnd : uint8_t { AllAccepted, Rejected, Stopped, Failed };

// How the check of one step's draft ended. `stops`: whether the model's token at the first place not accepted ends the
// reply or its thinking.
constexpr DraftEnd draftEnd(bool failed, bool finished, uint32_t drafted, uint32_t accepted, bool stops) noexcept {
  if (failed) return DraftEnd::Failed;
  if (finished) return DraftEnd::Stopped;
  if (accepted == drafted) return DraftEnd::AllAccepted;
  return stops ? DraftEnd::Stopped : DraftEnd::Rejected;
}

struct DraftCheck final {
  DraftSource source = DraftSource::Head;
  DraftEnd end = DraftEnd::AllAccepted;
  uint32_t drafted = 0, accepted = 0;
  // Of a reject of the head's own draft: the head had no row for the model's token.
  bool outsideList = false;
};

// Tokens: the counts, and each output token's own picks.
enum class ExpertTraceMode : uint32_t { Off = 0, Counts = 1, Tokens = 2 };

// What the lab knows of the model's requests: which finished last, how the checks of their drafts ended, and, while
// expert tracing is on, how often each routed layer picked each expert and the share of the router's weight it gave.
// Empty until the first lab request, and never a reason for a request to fail. Its answers are JSON (docs/lab.md).
class Lab final {
public:
  static constexpr size_t keptRequests = 64;
  // The most tokens of one draft.
  static constexpr uint32_t draftPlaces = 7;
  // Of all requests' tokens, 1,124 bytes each on 28 layers. The requests that ended first lose theirs first.
  static constexpr size_t tokenBytes = 64'000'000;
  // About 3.5 KB of JSON a token keep a page below the frame's 32 MiB.
  static constexpr uint64_t tokensPerPage = 2000;
  using Arguments = std::array<uint64_t, 3>;
  // Turns the route slots on or off; answers why it could not.
  using TraceSwitch = std::function<std::optional<std::string>(bool on)>;

  explicit Lab(uint32_t layers, size_t tokenBudget = tokenBytes)
      : layers_(layers), tokenBudget_(tokenBudget), totals_(layers) {}

  [[nodiscard]] std::string answer(uint32_t operation, const Arguments &arguments, const TraceSwitch &trace);

  // `promptTokens`: the prompt's, without a replay's own output.
  void begin(uint64_t id, uint32_t promptTokens) noexcept;
  // Rows of the request that ran and stand. Rows it ran before, which a replay runs again, count as replayed.
  // `tokens`: the token each row read.
  void count(uint64_t id, const RoutedRows &rows, std::span<const uint32_t> tokens) noexcept;
  // The trace's rows of `lane` that hold the request's next `tokens`.
  void count(uint64_t id, const RouteTrace &trace, uint32_t lane, std::span<const uint32_t> tokens) noexcept {
    if (mode_ == ExpertTraceMode::Off) return;
    trace.visit(lane, static_cast<uint32_t>(tokens.size()), [&](const RoutedRows &part) {
      count(id, part, tokens.first(part.rows));
      tokens = tokens.subspan(part.rows);
    });
  }
  // One step's draft of the request, checked.
  void check(uint64_t id, const DraftCheck &check) noexcept;
  void end(uint64_t id) noexcept;
  void describeDraftList(std::optional<DraftListInfo> list) noexcept { draftList_ = list; }

private:
  // The checks of one source's drafts, by how they ended and, but for a failure, by a place in the draft, from 1.
  struct DraftUse final {
    using Places = std::array<uint64_t, draftPlaces>;
    uint64_t checks = 0, drafted = 0, accepted = 0, failed = 0;
    // By the last place of the draft; then by the first not accepted, and those rejects at a token outside the list.
    Places allAccepted{}, rejected{}, stopped{}, outsideList{};
  };
  // By DraftSource.
  using Drafts = std::array<DraftUse, 3>;
  // By layer, then expert.
  struct Use final {
    explicit Use(uint32_t layers) : counts(size_t{layers} * LATENT_EXPERTS), share(counts.size()) {}
    void add(const RoutedRows &rows, uint32_t first, uint32_t end);
    void add(const Use &other);
    uint64_t rows = 0;
    std::vector<uint64_t> counts;
    std::vector<double> share;
  };
  struct Experts final {
    explicit Experts(uint32_t layers) : prompt(layers), generated(layers) {}
    void add(const Experts &other);
    Use prompt, generated;
    uint64_t requests = 0, replayed = 0;
  };
  // Each output token's picks: the token's two halves, then for each layer its experts and their shares of 65535.
  struct Tokens final {
    std::deque<uint16_t> words;
    // False where the budget left some out, which are then the last ones or all.
    bool complete = true;
  };
  struct Request final {
    uint64_t id = 0;
    uint32_t promptTokens = 0;
    // The position its rows are counted up to.
    uint32_t countedTo = 0;
    // None where tracing was off, or changed while it ran.
    std::optional<Experts> experts;
    // None but in the mode Tokens.
    std::optional<Tokens> tokens;
    bool inTotals = true;
    Drafts drafts{};
  };

  [[nodiscard]] std::string setMode(uint64_t mode, const TraceSwitch &trace);
  [[nodiscard]] std::string totals() const;
  [[nodiscard]] std::string kept() const;
  [[nodiscard]] std::string draftTotals() const;
  [[nodiscard]] std::string requestDrafts(uint64_t id) const;
  [[nodiscard]] std::string request(uint64_t id, uint64_t from, uint64_t count) const;
  void appendTokens(std::string &out, const Request &request, uint64_t from, uint64_t count) const;
  // The rows from `first` on, the request's next output tokens.
  void record(Request &request, const RoutedRows &rows, uint32_t first, std::span<const uint32_t> tokens);
  void drop(Tokens &tokens) noexcept;
  [[nodiscard]] size_t tokenWords() const noexcept { return 2 + size_t{layers_} * LATENT_ROUTES * 2; }

  uint32_t layers_;
  size_t tokenBudget_, tokenBytes_ = 0;
  bool keeping_ = false;
  ExpertTraceMode mode_ = ExpertTraceMode::Off;
  std::unordered_map<uint64_t, Request> running_;
  std::deque<Request> kept_;
  Experts totals_;
  Drafts draftTotals_{};
  std::optional<DraftListInfo> draftList_;
};

} // namespace splash::model
