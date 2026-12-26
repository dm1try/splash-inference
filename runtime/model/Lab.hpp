#pragma once

#include "metal/abi/LatentExperts.h"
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

// A lab request's operations. Each group of 256 is one kind of measurement; 0x200 is free for the next.
enum class LabOperation : uint32_t {
  // Argument: an ExpertTraceMode. The first one starts the kept list, also with the mode Off.
  SetExpertTrace = 0x101,
  ExpertTotals = 0x102,
  KeptRequests = 0x103,
  // Argument: the request's id.
  RequestExperts = 0x104,
  ResetExpertTotals = 0x105,
};

enum class ExpertTraceMode : uint32_t { Off = 0, Counts = 1 };

// What the lab knows of the model's requests: which finished last, and, while expert tracing is on, how
// often each routed layer picked each expert and the share of the router's weight it gave. Empty until the first lab
// request, and never a reason for a request to fail. Its answers are JSON.
class Lab final {
public:
  static constexpr size_t keptRequests = 64;
  using Arguments = std::array<uint64_t, 3>;
  // Turns the route slots on or off; answers why it could not.
  using TraceSwitch = std::function<std::optional<std::string>(bool on)>;

  explicit Lab(uint32_t layers) : layers_(layers), totals_(layers) {}

  [[nodiscard]] std::string answer(uint32_t operation, const Arguments &arguments, const TraceSwitch &trace);

  // `promptTokens`: the prompt's, without a replay's own output.
  void begin(uint64_t id, uint32_t promptTokens) noexcept;
  // Rows of the request that ran and stand. Rows it ran before, which a replay runs again, count as replayed.
  void count(uint64_t id, const RoutedRows &rows) noexcept;
  // The trace's rows of `lane` that hold the request's `rows` next tokens.
  void count(uint64_t id, const RouteTrace &trace, uint32_t lane, uint32_t rows) noexcept {
    if (mode_ != ExpertTraceMode::Off)
      trace.visit(lane, rows, [&](const RoutedRows &part) { count(id, part); });
  }
  void end(uint64_t id) noexcept;

private:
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
  struct Request final {
    uint64_t id = 0;
    uint32_t promptTokens = 0;
    // The position its rows are counted up to.
    uint32_t countedTo = 0;
    // None where tracing was off, or changed while it ran.
    std::optional<Experts> experts;
    bool inTotals = true;
  };

  [[nodiscard]] std::string setMode(uint64_t mode, const TraceSwitch &trace);
  [[nodiscard]] std::string totals() const;
  [[nodiscard]] std::string kept() const;
  [[nodiscard]] std::string request(uint64_t id) const;

  uint32_t layers_;
  bool keeping_ = false;
  ExpertTraceMode mode_ = ExpertTraceMode::Off;
  std::unordered_map<uint64_t, Request> running_;
  std::deque<Request> kept_;
  Experts totals_;
};

} // namespace splash::model
