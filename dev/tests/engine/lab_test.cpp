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

// The output token at `index`; the largest ids need more than 16 bits.
uint32_t tokenAt(uint32_t index) { return 70'000 + index; }

struct Bench {
  explicit Bench(size_t tokenBudget = Lab::tokenBytes) : lab(kLayers, tokenBudget) {}
  Lab lab;
  std::vector<bool> switched;
  std::optional<std::string> refusal;

  std::string ask(LabOperation operation, uint64_t argument = 0, uint64_t from = 0, uint64_t count = 0) {
    return lab.answer(static_cast<uint32_t>(operation), {argument, from, count}, [&](bool on) {
      if (!refusal) switched.push_back(on);
      return refusal;
    });
  }
  std::string mode(ExpertTraceMode mode) { return ask(LabOperation::SetExpertTrace, static_cast<uint64_t>(mode)); }
  // Each row reads the token its position names.
  void run(uint64_t id, uint32_t position, uint32_t rows) {
    std::vector<uint32_t> tokens(rows);
    for (uint32_t i = 0; i < rows; ++i) tokens[i] = tokenAt(position + i);
    lab.count(id, Rows(position, rows).view, tokens);
  }
  std::string tokens(uint64_t id, uint64_t from, uint64_t count) {
    return ask(LabOperation::RequestExperts, id, from, count);
  }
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

// An admission that falls through ends the request, which begins again later under its id.
void aRequestThatBeginsAgainIsOne() {
  Bench b;
  b.mode(ExpertTraceMode::Counts);
  b.lab.begin(1, 1);
  b.lab.end(1);
  b.lab.begin(1, 1);
  b.run(1, 0, 2);
  require(has(b.totals(), "\"requests\":1,"), "a request that began again is two in the totals");
  b.lab.end(1);
  const std::string kept = b.ask(LabOperation::KeptRequests);
  require(kept.find("\"request_id\":1") == kept.rfind("\"request_id\":1"), "a request that began again is kept twice");
  require(has(b.request(1), "\"prompt_rows\":1,\"generated_rows\":1,"), "a request that began again lost its rows");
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
  require(has(b.ask(static_cast<LabOperation>(0x301)), "lab_unsupported"), "an unknown operation is taken");
}

// Logits that are not finite pick no expert: the kernels then write LATENT_EXPERTS and weights that are no numbers.
void rowsWithoutPicks() {
  Bench b;
  b.mode(ExpertTraceMode::Counts);
  b.lab.begin(1, 1);
  Rows rows(0, 1);
  rows.experts[0] = LATENT_EXPERTS;
  rows.weights[1] = std::numeric_limits<float>::quiet_NaN();
  b.lab.count(1, rows.view, std::vector<uint32_t>{1});
  b.lab.end(1);
  const auto counts = numbers(b.request(1), "prompt", "counts");
  require(std::accumulate(counts.begin(), counts.end(), 0.0) == kLayers * LATENT_ROUTES - 2, "a pick of no expert counts");
}

// The entry of the output token at `index`, which ran at `position`.
std::string tokenEntry(uint32_t index, uint32_t position) {
  std::string experts, share;
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    for (uint32_t i = 0; i < LATENT_ROUTES; ++i) {
      const std::string_view before = i ? "," : layer ? "],[" : "";
      experts += std::string(before) + std::to_string(position + layer + i);
      share += std::string(before) + "0.1";
    }
  return "{\"index\":" + std::to_string(index) + ",\"token\":" + std::to_string(tokenAt(position)) +
         ",\"experts\":[[" + experts + "]],\"share\":[[" + share + "]]}";
}

void tokensAreTheOutputs() {
  Bench b;
  b.mode(ExpertTraceMode::Counts);
  b.lab.begin(1, 1);
  b.run(1, 0, 2);
  b.lab.end(1);
  require(b.mode(ExpertTraceMode::Tokens) == "{\"mode\":\"tokens\"}" && b.switched == std::vector<bool>{true},
          "the mode tokens is not the counts' trace with more");
  b.lab.begin(2, 3);
  b.run(2, 0, 4);
  b.run(2, 4, 2);
  // A replay: its rows are listed once, and one token had not run.
  b.run(2, 1, 6);
  b.lab.end(2);
  require(has(b.tokens(1, 0, 5), ",\"tokens\":null}"), "a request counted without its tokens has some");
  const std::string all = b.tokens(2, 0, 100);
  require(has(all, "\"tokens\":{\"from\":0,\"count\":4,\"available\":4,\"complete\":true,\"entries\":[" + tokenEntry(0, 3) +
                       "," + tokenEntry(1, 4) + "," + tokenEntry(2, 5) + "," + tokenEntry(3, 6) + "]}}"),
          "wrong tokens: " + all.substr(0, 400));
  require(has(b.tokens(2, 1, 2), "\"count\":2,\"available\":4,\"complete\":true,\"entries\":[" + tokenEntry(1, 4) + "," +
                                     tokenEntry(2, 5) + "]}}"),
          "a page holds other tokens");
  require(has(b.tokens(2, ~0ULL, ~0ULL), "\"from\":4,\"count\":0,\"available\":4,\"complete\":true,\"entries\":[]}"),
          "a page past the end holds tokens");
  holds(b.request(2), "generated", {3, 4, 5, 6}, "the mode tokens");
  // A mode change drops the tokens of a request that runs, as its counters.
  b.lab.begin(3, 1);
  b.run(3, 0, 3);
  b.mode(ExpertTraceMode::Counts);
  b.lab.end(3);
  require(has(b.tokens(3, 0, 1), "\"counted\":false},\"tokens\":null}"), "a mode change kept a part of the tokens");
}

void tokensHaveABudget() {
  constexpr size_t kToken = 2 * (2 + kLayers * LATENT_ROUTES * 2);
  Bench b(5 * kToken + 1);
  b.mode(ExpertTraceMode::Tokens);
  for (const uint64_t id : {1, 2}) {
    b.lab.begin(id, 1);
    b.run(id, 0, 3);
    b.lab.end(id);
  }
  // The third needs the first one's place only.
  b.lab.begin(3, 1);
  b.run(3, 0, 4);
  b.lab.end(3);
  require(has(b.tokens(1, 0, 9), "\"available\":0,\"complete\":false"), "the oldest tokens did not go first");
  require(has(b.tokens(2, 0, 9), "\"available\":2,\"complete\":true") &&
              has(b.tokens(3, 0, 9), "\"available\":3,\"complete\":true"),
          "a newer request lost its tokens");
  holds(b.request(1), "generated", {1, 2}, "a request whose tokens went");
  // One request over the budget alone keeps its first tokens and all its counts.
  b.lab.begin(4, 1);
  b.run(4, 0, 4);
  b.run(4, 4, 4);
  b.run(4, 8, 1);
  b.lab.end(4);
  require(has(b.tokens(4, 0, 9), "\"available\":5,\"complete\":false"), "the budget does not hold");
  require(has(b.request(4), "\"generated_rows\":8,"), "the budget took counts");
  // Kept requests give their place back as they leave.
  for (uint64_t id = 10; id < 10 + Lab::keptRequests; ++id) b.lab.begin(id, 1), b.lab.end(id);
  b.lab.begin(5, 1);
  b.run(5, 0, 6);
  b.lab.end(5);
  require(has(b.tokens(5, 0, 9), "\"available\":5,\"complete\":true"), "a request that left holds its place");
}

// The largest page of the real model stays below a frame's JSON limit.
void aPageFitsAFrame() {
  constexpr uint32_t kModelLayers = 28;
  Lab lab(kModelLayers);
  const auto trace = [](bool) { return std::optional<std::string>{}; };
  static_cast<void>(lab.answer(static_cast<uint32_t>(LabOperation::SetExpertTrace), {2, 0, 0}, trace));
  constexpr uint32_t kRows = Lab::tokensPerPage + 1;
  const std::vector<uint32_t> experts(size_t{kModelLayers} * kRows * LATENT_ROUTES, LATENT_EXPERTS - 1);
  const std::vector<float> weights(experts.size(), 0.0123456F);
  lab.begin(1, 0);
  lab.count(1, {0, kRows, experts.data(), weights.data(), uint64_t{kRows} * LATENT_ROUTES},
            std::vector<uint32_t>(kRows, 260'000));
  lab.end(1);
  const auto page = lab.answer(static_cast<uint32_t>(LabOperation::RequestExperts), {1, 0, ~0ULL}, trace);
  require(has(page, "\"count\":2000,\"available\":2001,"), "a page is not limited");
  require(page.size() < 16'000'000, "the largest page has " + std::to_string(page.size()) + " bytes");
}

void theEndOfACheck() {
  using enum splash::model::DraftEnd;
  using splash::model::draftEnd;
  // As each branch of the decode step leaves its result: failed, finished, drafted, accepted, and whether the model's
  // own token stops the reply or its thinking.
  require(draftEnd(false, false, 3, 3, false) == AllAccepted, "a whole draft");
  // The token after a whole draft is no part of its check.
  require(draftEnd(false, false, 3, 3, true) == AllAccepted, "a stop after a whole draft");
  for (uint32_t accepted = 0; accepted < 3; ++accepted) {
    require(draftEnd(false, false, 3, accepted, false) == Rejected, "a reject");
    require(draftEnd(false, false, 3, accepted, true) == Stopped, "the thinking's end");
    require(draftEnd(false, true, 3, accepted, false) == Stopped, "the reply's end");
    require(draftEnd(true, false, 3, accepted, false) == Failed, "a failure");
  }
  require(draftEnd(true, false, 3, 3, false) == Failed, "a failure after a whole draft");
}

void draftsAreCountedByPlace() {
  using enum splash::model::DraftEnd;
  using splash::model::DraftSource;
  Bench b;
  const auto drafts = [&](uint64_t id) { return b.ask(LabOperation::RequestDrafts, id); };
  // Nothing is counted before the lab is asked.
  b.lab.begin(1, 1);
  b.lab.check(1, {.end = AllAccepted, .drafted = 1, .accepted = 1});
  b.lab.end(1);
  b.mode(ExpertTraceMode::Off);
  b.lab.begin(2, 1);
  b.lab.begin(3, 1);
  b.lab.check(2, {.end = AllAccepted, .drafted = 3, .accepted = 3});
  b.lab.check(2, {.end = AllAccepted, .drafted = 1, .accepted = 1});
  b.lab.check(2, {.end = Rejected, .drafted = 3, .accepted = 0, .outsideList = true});
  b.lab.check(2, {.end = Rejected, .drafted = 3, .accepted = 0});
  b.lab.check(2, {.end = Rejected, .drafted = 3, .accepted = 2, .outsideList = true});
  b.lab.check(2, {.end = Stopped, .drafted = 2, .accepted = 1});
  b.lab.check(2, {.end = Failed, .drafted = 2, .accepted = 1});
  b.lab.check(2, {.source = DraftSource::Lookup, .end = Rejected, .drafted = 7, .accepted = 6});
  b.lab.check(3, {.source = DraftSource::Model, .end = AllAccepted, .drafted = 7, .accepted = 7});
  // What no draft can be.
  b.lab.check(3, {.end = AllAccepted, .drafted = 0, .accepted = 0});
  b.lab.check(3, {.end = AllAccepted, .drafted = 8, .accepted = 8});
  b.lab.end(2);
  b.lab.end(3);
  const std::string none = "\"all_accepted\":[0,0,0,0,0,0,0],\"rejected\":[0,0,0,0,0,0,0],"
                           "\"rejected_outside_list\":[0,0,0,0,0,0,0],\"stopped\":[0,0,0,0,0,0,0],\"failed\":0}";
  const std::string head = "\"drafts\":{\"head\":{\"checks\":7,\"drafted\":17,\"accepted\":8,"
                           "\"all_accepted\":[1,0,1,0,0,0,0],\"rejected\":[2,0,1,0,0,0,0],"
                           "\"rejected_outside_list\":[1,0,1,0,0,0,0],\"stopped\":[0,1,0,0,0,0,0],\"failed\":1}";
  const std::string lookup = ",\"lookup\":{\"checks\":1,\"drafted\":7,\"accepted\":6,"
                             "\"all_accepted\":[0,0,0,0,0,0,0],\"rejected\":[0,0,0,0,0,0,1],"
                             "\"rejected_outside_list\":[0,0,0,0,0,0,0],\"stopped\":[0,0,0,0,0,0,0],\"failed\":0}";
  require(drafts(2) == "{" + head + lookup + ",\"model\":{\"checks\":0,\"drafted\":0,\"accepted\":0," + none + "}}",
          "wrong drafts: " + drafts(2));
  require(has(b.ask(LabOperation::DraftTotals), "{\"draft_list\":null," + head + lookup), "wrong totals");
  require(has(b.ask(LabOperation::DraftTotals), "\"model\":{\"checks\":1,\"drafted\":7,\"accepted\":7,"),
          "the totals miss a request");
  require(has(drafts(1), "\"code\":\"request_not_kept\""), "a request from before the lab is kept");
  b.lab.describeDraftList(splash::model::DraftListInfo(std::vector<uint32_t>{0, 7}));
  require(has(b.ask(LabOperation::DraftTotals), "{\"draft_list\":{\"rows\":2,\"changed\":1,\"hash\":\"") &&
              has(b.ask(LabOperation::DraftTotals), "\",\"ring_rows\":" + std::to_string(TEXT_PROXY_CTX_ROWS) + "},"),
          "the draft list is not described");
}

} // namespace

int main() {
  try {
    rowsAreThePromptsOrTheReplys();
    replayedRowsCountOnce();
    totalsAreTheRequests();
    aRequestThatBeginsAgainIsOne();
    everyRequestIsKept();
    refusals();
    rowsWithoutPicks();
    tokensAreTheOutputs();
    tokensHaveABudget();
    aPageFitsAFrame();
    theEndOfACheck();
    draftsAreCountedByPlace();
  } catch (const std::exception &error) {
    std::cerr << "lab_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "lab_test: PASS\n";
  return 0;
}
