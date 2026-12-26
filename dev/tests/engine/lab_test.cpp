// The lab's expert counters (model::Lab): which rows count, for whom, and as what.
#include "TestChecks.hpp"
#include "model/Lab.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using splash::model::ExpertTraceMode;
using splash::model::kRoutedScale;
using splash::model::Lab;
using splash::model::LabOperation;
using splash::model::RoutedRows;
using splash::test::require;

namespace {

constexpr uint32_t kLayers = 3;

// Rows whose picks tell their position and layer: a row at `position` picks experts position + layer, + 1, ... + 9.
struct Rows {
  Rows(uint32_t position, uint32_t rows)
      : experts(uint64_t{kLayers} * rows * LATENT_ROUTES), weights(experts.size(), kRoutedScale / LATENT_ROUTES),
        view{position, rows, experts.data(), weights.data(), uint64_t{rows} * LATENT_ROUTES} {
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t i = 0; i < LATENT_ROUTES; ++i)
          experts[(size_t{layer} * rows + row) * LATENT_ROUTES + i] = position + row + layer + i;
  }
  std::vector<uint32_t> experts;
  std::vector<float> weights;
  RoutedRows view;
};

bool has(const std::string &json, std::string_view part) { return json.find(part) != std::string::npos; }

// The numbers of the layer lists `name` of the object `section`.
std::vector<double> numbers(const std::string &json, const std::string &section, const std::string &name) {
  const size_t object = json.find("\"" + section + "\":{");
  require(object != std::string::npos, "no " + section + " in the answer");
  size_t at = json.find("\"" + name + "\":[[", object);
  require(at != std::string::npos, "no " + name + " in the answer");
  at = json.find("[[", at) + 2;
  std::vector<double> values;
  uint32_t layers = 1;
  for (;;) {
    size_t used = 0;
    values.push_back(std::stod(json.substr(at, 32), &used));
    at += used;
    if (json[at] == ',') ++at;
    else if (json.compare(at, 3, "],[") == 0) at += 3, ++layers;
    else break;
  }
  require(json.compare(at, 2, "]]") == 0 && layers == kLayers && values.size() == size_t{kLayers} * LATENT_EXPERTS,
          name + " is not a list of experts for each layer");
  return values;
}

// The counters hold exactly the rows at `positions`, each layer's its own, and their shares add up to the rows.
void holds(const std::string &json, const std::string &section, const std::vector<uint32_t> &positions,
           const std::string &what) {
  std::vector<double> expected(size_t{kLayers} * LATENT_EXPERTS);
  for (const uint32_t position : positions)
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t i = 0; i < LATENT_ROUTES; ++i) ++expected[size_t{layer} * LATENT_EXPERTS + position + layer + i];
  require(numbers(json, section, "counts") == expected, what + ": wrong " + section + " counts");
  const auto share = numbers(json, section, "share");
  for (size_t i = 0; i < share.size(); ++i)
    require(std::abs(share[i] - expected[i] / LATENT_ROUTES) < 1e-5, what + ": wrong " + section + " share");
}

struct Bench {
  Lab lab{kLayers};
  std::vector<bool> switched;
  std::optional<std::string> refusal;

  std::string ask(LabOperation operation, uint64_t argument = 0) {
    return lab.answer(static_cast<uint32_t>(operation), {argument, 0, 0}, [&](bool on) {
      if (!refusal) switched.push_back(on);
      return refusal;
    });
  }
  std::string mode(ExpertTraceMode mode) { return ask(LabOperation::SetExpertTrace, static_cast<uint64_t>(mode)); }
  void run(uint64_t id, uint32_t position, uint32_t rows) { lab.count(id, Rows(position, rows).view); }
  std::string request(uint64_t id) { return ask(LabOperation::RequestExperts, id); }
  std::string totals() { return ask(LabOperation::ExpertTotals); }
};

void rowsAreThePromptsOrTheReplys() {
  Bench b;
  require(b.mode(ExpertTraceMode::Counts) == "{\"mode\":\"counts\"}", "the mode is not answered");
  b.lab.begin(7, 5);
  // Two tokens came from the cache. A chunk may hold the prompt's end and more.
  b.run(7, 2, 3);
  b.run(7, 5, 1);
  b.run(7, 6, 3);
  require(has(b.request(7), "\"code\":\"request_not_kept\""), "a running request is kept already");
  b.lab.end(7);
  const std::string answer = b.request(7);
  require(has(answer, "\"request\":{\"request_id\":7,\"counted\":true,\"prompt_rows\":3,\"generated_rows\":4,"
                      "\"replayed_rows\":0}"),
          "wrong rows: " + answer.substr(0, 200));
  holds(answer, "prompt", {2, 3, 4}, "one request");
  holds(answer, "generated", {5, 6, 7, 8}, "one request");
}

void replayedRowsCountOnce() {
  Bench b;
  b.mode(ExpertTraceMode::Counts);
  b.lab.begin(1, 4);
  b.run(1, 0, 4);
  b.run(1, 4, 2);
  // It lost its lane: its prompt and its output run again as one prompt, with one token that had not run.
  b.run(1, 0, 3);
  b.run(1, 3, 4);
  b.run(1, 7, 1);
  b.lab.end(1);
  const std::string answer = b.request(1);
  require(has(answer, "\"prompt_rows\":4,\"generated_rows\":4,\"replayed_rows\":6"), "a replay's rows count twice");
  holds(answer, "prompt", {0, 1, 2, 3}, "a replay");
  holds(answer, "generated", {4, 5, 6, 7}, "a replay");
}

void totalsAreTheRequests() {
  Bench b;
  b.mode(ExpertTraceMode::Counts);
  b.lab.begin(1, 2);
  b.lab.begin(2, 1);
  b.run(1, 0, 2);
  b.run(2, 0, 1);
  b.run(1, 2, 1);
  b.lab.end(1);
  // Request 2 still runs.
  std::string answer = b.totals();
  require(has(answer, "\"requests\":2,\"prompt_rows\":3,\"generated_rows\":1,"), "the totals leave out a request");
  holds(answer, "prompt", {0, 0, 1}, "totals");
  holds(answer, "generated", {2}, "totals");
  b.ask(LabOperation::ResetExpertTotals);
  b.run(2, 1, 1);
  b.lab.begin(3, 1);
  b.run(3, 0, 1);
  b.lab.end(3);
  b.lab.end(2);
  answer = b.totals();
  require(has(answer, "\"requests\":1,\"prompt_rows\":1,\"generated_rows\":0,"),
          "a request that ran at the reset is in the totals");
  require(has(b.request(2), "\"prompt_rows\":1,\"generated_rows\":1,"), "a reset took a request's own counters");
}

// Which requests are kept does not depend on the trace: one without counters says so.
void everyRequestIsKept() {
  Bench b;
  b.lab.begin(1, 1);
  b.lab.end(1);
  require(b.ask(LabOperation::KeptRequests) == "{\"mode\":\"off\",\"requests\":[]}", "requests are kept unasked");
  b.mode(ExpertTraceMode::Off);
  require(b.switched.empty(), "the mode off allocates");
  b.lab.begin(2, 1);
  b.run(2, 0, 1);
  b.lab.end(2);
  require(b.ask(LabOperation::KeptRequests) == "{\"mode\":\"off\",\"requests\":[{\"request_id\":2,\"counted\":false}]}",
          "a request without counters is not kept");
  require(b.request(2) == "{\"mode\":\"off\",\"request\":{\"request_id\":2,\"counted\":false},\"prompt\":null,"
                          "\"generated\":null}",
          "a request without counters has some");
  // The mode changes while a request runs: its rows from there on alone would mislead.
  b.lab.begin(3, 1);
  b.mode(ExpertTraceMode::Counts);
  b.run(3, 0, 1);
  b.lab.begin(4, 1);
  b.run(4, 0, 1);
  b.lab.end(3);
  b.mode(ExpertTraceMode::Counts);
  b.run(4, 1, 1);
  b.lab.end(4);
  b.lab.begin(5, 1);
  b.run(5, 0, 1);
  b.mode(ExpertTraceMode::Off);
  b.lab.end(5);
  require(b.switched == std::vector<bool>{true, false}, "the slots do not follow the mode");
  const std::string kept = b.ask(LabOperation::KeptRequests);
  require(has(kept, "{\"request_id\":3,\"counted\":false}") && has(kept, "{\"request_id\":5,\"counted\":false}") &&
              has(kept, "{\"request_id\":4,\"counted\":true,\"prompt_rows\":1,\"generated_rows\":1,"),
          "wrong requests counted over a mode change");
  require(has(b.totals(), "\"requests\":1,"), "the totals did not outlive the trace");
  for (uint64_t id = 10; id < 10 + Lab::keptRequests; ++id) b.lab.begin(id, 1), b.lab.end(id);
  require(has(b.request(4), "request_not_kept") && has(b.request(10), "\"request_id\":10"),
          "not the last requests are kept");
}

void refusals() {
  Bench b;
  b.refusal = "no \"memory\"";
  require(b.mode(ExpertTraceMode::Counts) == "{\"error\":{\"code\":\"lab_no_memory\",\"message\":\"no memory\"}}",
          "a refused trace is not told");
  require(has(b.ask(LabOperation::KeptRequests), "\"mode\":\"off\""), "a refused trace is on");
  require(has(b.ask(LabOperation::SetExpertTrace, 9), "lab_unsupported"), "an unknown mode is taken");
  require(has(b.ask(static_cast<LabOperation>(0x201)), "lab_unsupported"), "an unknown operation is taken");
}

// Logits that are not finite pick no expert: the kernels then write LATENT_EXPERTS and weights that are no numbers.
void rowsWithoutPicks() {
  Bench b;
  b.mode(ExpertTraceMode::Counts);
  b.lab.begin(1, 1);
  Rows rows(0, 1);
  rows.experts[0] = LATENT_EXPERTS;
  rows.weights[1] = std::numeric_limits<float>::quiet_NaN();
  b.lab.count(1, rows.view);
  b.lab.end(1);
  const auto counts = numbers(b.request(1), "prompt", "counts");
  require(std::accumulate(counts.begin(), counts.end(), 0.0) == kLayers * LATENT_ROUTES - 2, "a pick of no expert counts");
}

} // namespace

int main() {
  try {
    rowsAreThePromptsOrTheReplys();
    replayedRowsCountOnce();
    totalsAreTheRequests();
    everyRequestIsKept();
    refusals();
    rowsWithoutPicks();
  } catch (const std::exception &error) {
    std::cerr << "lab_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "lab_test: PASS\n";
  return 0;
}
