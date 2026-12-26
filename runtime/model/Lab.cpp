#include "model/Lab.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <tuple>
#include <utility>

namespace splash::model {
namespace {

// Seven digits keep a share's sum within 1e-6 of its rows at half the length of an exact double.
constexpr int kShareDigits = 7;
// A token's share is kept in 16 bits.
constexpr double kShareSteps = 65535.0;
constexpr int kTokenShareDigits = 4;
constexpr uint16_t kNoExpert = 0xFFFF;

void append(std::string &out, uint64_t value) {
  char text[24];
  out.append(text, std::to_chars(text, text + sizeof(text), value).ptr);
}

void append(std::string &out, double value, int digits = kShareDigits) {
  char text[32];
  out.append(text, std::to_chars(text, text + sizeof(text), value, std::chars_format::general, digits).ptr);
}

void field(std::string &out, std::string_view name, uint64_t value) {
  out.append(",\"").append(name).append("\":");
  append(out, value);
}

template <class T> void layerLists(std::string &out, const std::vector<T> &values) {
  for (size_t i = 0; i < values.size(); ++i) {
    out += i % LATENT_EXPERTS ? "," : i ? "],[" : "[[";
    append(out, values[i]);
  }
  out += "]]";
}

// `code` and `message` are literals without a character to escape, or a mode call's reason.
std::string error(std::string_view code, std::string_view message) {
  std::string out = "{\"error\":{\"code\":\"";
  out.append(code).append("\",\"message\":\"");
  for (const char c : message)
    if (c != '"' && c != '\\' && static_cast<unsigned char>(c) >= 0x20) out += c;
  return out + "\"}}";
}

std::string_view name(ExpertTraceMode mode) noexcept {
  switch (mode) {
    case ExpertTraceMode::Off: return "off";
    case ExpertTraceMode::Counts: return "counts";
    case ExpertTraceMode::Tokens: return "tokens";
  }
  return "off";
}

std::string opened(ExpertTraceMode mode) { return "{\"mode\":\"" + std::string(name(mode)) + '"'; }

} // namespace

void Lab::Use::add(const RoutedRows &from, uint32_t first, uint32_t end) {
  const size_t layers = counts.size() / LATENT_EXPERTS;
  rows += end - first;
  for (size_t layer = 0; layer < layers; ++layer) {
    uint64_t *layerCounts = counts.data() + layer * LATENT_EXPERTS;
    double *layerShare = share.data() + layer * LATENT_EXPERTS;
    const uint32_t *experts = from.experts + layer * from.layerStride;
    const float *weights = from.weights + layer * from.layerStride;
    for (size_t i = size_t{first} * LATENT_ROUTES; i < size_t{end} * LATENT_ROUTES; ++i) {
      // Logits that are not finite leave no expert to pick, and weights that are no numbers.
      if (experts[i] >= LATENT_EXPERTS || !std::isfinite(weights[i])) continue;
      ++layerCounts[experts[i]];
      layerShare[experts[i]] += double{weights[i]} / double{kRoutedScale};
    }
  }
}

void Lab::Use::add(const Use &other) {
  rows += other.rows;
  for (size_t i = 0; i < counts.size(); ++i) counts[i] += other.counts[i], share[i] += other.share[i];
}

void Lab::Experts::add(const Experts &other) {
  prompt.add(other.prompt);
  generated.add(other.generated);
  requests += other.requests;
  replayed += other.replayed;
}

void Lab::begin(uint64_t id, uint32_t promptTokens) noexcept {
  if (!keeping_) return;
  // The engine ends a request whose admission fell through before it ran a row, and begins it again later.
  if (const auto again = std::ranges::find(kept_, id, &Request::id); again != kept_.end()) {
    if (again->experts && again->inTotals) totals_.requests -= again->experts->requests;
    if (again->tokens) drop(*again->tokens);
    kept_.erase(again);
  }
  try {
    Request request{.id = id, .promptTokens = promptTokens};
    if (mode_ != ExpertTraceMode::Off) request.experts.emplace(layers_).requests = 1;
    if (mode_ == ExpertTraceMode::Tokens) request.tokens.emplace();
    running_.insert_or_assign(id, std::move(request));
  } catch (...) {
    // Without the memory for its counters, a request is not kept.
  }
}

void Lab::drop(Tokens &tokens) noexcept {
  tokenBytes_ -= tokens.words.size() * sizeof(uint16_t);
  tokens.words = {};
  tokens.complete = false;
}

void Lab::record(Request &request, const RoutedRows &rows, uint32_t first, std::span<const uint32_t> tokens) {
  Tokens &kept = *request.tokens;
  const size_t bytes = tokenWords() * sizeof(uint16_t);
  for (uint32_t row = first; row < rows.rows && kept.complete; ++row) {
    for (auto &older : kept_) {
      if (tokenBytes_ + bytes <= tokenBudget_) break;
      if (older.tokens && !older.tokens->words.empty()) drop(*older.tokens);
    }
    // The tokens are listed by their place in the output, so none may be missing before the last.
    if (tokenBytes_ + bytes > tokenBudget_ ||
        kept.words.size() != (rows.position + row - request.promptTokens) * tokenWords()) {
      kept.complete = false;
      break;
    }
    kept.words.push_back(static_cast<uint16_t>(tokens[row]));
    kept.words.push_back(static_cast<uint16_t>(tokens[row] >> 16));
    for (uint32_t layer = 0; layer < layers_; ++layer) {
      const size_t at = layer * rows.layerStride + size_t{row} * LATENT_ROUTES;
      for (size_t i = at; i < at + LATENT_ROUTES; ++i)
        kept.words.push_back(rows.experts[i] < LATENT_EXPERTS ? static_cast<uint16_t>(rows.experts[i]) : kNoExpert);
      for (size_t i = at; i < at + LATENT_ROUTES; ++i) {
        const double share = std::isfinite(rows.weights[i]) ? double{rows.weights[i]} / double{kRoutedScale} : 0.0;
        kept.words.push_back(static_cast<uint16_t>(std::lround(std::clamp(share, 0.0, 1.0) * kShareSteps)));
      }
    }
    tokenBytes_ += bytes;
  }
}

void Lab::count(uint64_t id, const RoutedRows &rows, std::span<const uint32_t> tokens) noexcept {
  const auto found = running_.find(id);
  if (found == running_.end() || !found->second.experts) return;
  Request &request = found->second;
  // The rows' part before `position`, as an index into them.
  const auto until = [&](uint32_t position) {
    return std::min(rows.rows, position > rows.position ? position - rows.position : 0);
  };
  const uint32_t replayed = until(request.countedTo);
  const uint32_t prompt = std::max(replayed, until(request.promptTokens));
  request.experts->replayed += replayed;
  request.experts->prompt.add(rows, replayed, prompt);
  request.experts->generated.add(rows, prompt, rows.rows);
  request.countedTo = std::max(request.countedTo, rows.position + rows.rows);
  if (!request.tokens) return;
  try {
    record(request, rows, prompt, tokens);
  } catch (...) {
    // Without the row that the memory ran out in, which the budget has not counted yet.
    request.tokens->words.resize(request.tokens->words.size() / tokenWords() * tokenWords());
    request.tokens->complete = false;
  }
}

void Lab::check(uint64_t id, const DraftCheck &check) noexcept {
  if (!keeping_ || !check.drafted || check.drafted > draftPlaces || check.accepted > check.drafted) return;
  const auto add = [&](Drafts &drafts) {
    DraftUse &use = drafts[static_cast<size_t>(check.source)];
    ++use.checks;
    use.drafted += check.drafted;
    use.accepted += check.accepted;
    // A check that is not all accepted ended before its last place.
    const size_t place = std::min(check.accepted, check.drafted - 1);
    switch (check.end) {
      case DraftEnd::AllAccepted: ++use.allAccepted[check.drafted - 1]; break;
      case DraftEnd::Rejected:
        ++use.rejected[place];
        use.outsideList[place] += check.outsideList;
        break;
      case DraftEnd::Stopped: ++use.stopped[place]; break;
      case DraftEnd::Failed: ++use.failed; break;
    }
  };
  add(draftTotals_);
  if (const auto found = running_.find(id); found != running_.end()) add(found->second.drafts);
}

void Lab::end(uint64_t id) noexcept {
  const auto found = running_.find(id);
  if (found == running_.end()) return;
  try {
    if (kept_.size() == keptRequests) {
      if (kept_.front().tokens) drop(*kept_.front().tokens);
      kept_.pop_front();
    }
    kept_.push_back(std::move(found->second));
    if (kept_.back().experts && kept_.back().inTotals) totals_.add(*kept_.back().experts);
  } catch (...) {
    // It is not kept, then.
  }
  running_.erase(found);
}

std::string Lab::answer(uint32_t operation, const Arguments &arguments, const TraceSwitch &trace) {
  switch (static_cast<LabOperation>(operation)) {
    case LabOperation::SetExpertTrace: return setMode(arguments[0], trace);
    case LabOperation::ExpertTotals: return totals();
    case LabOperation::KeptRequests: return kept();
    case LabOperation::RequestExperts: return request(arguments[0], arguments[1], arguments[2]);
    case LabOperation::ResetExpertTotals:
      totals_ = Experts(layers_);
      // The totals hold whole requests: one that runs now is left out of them.
      for (auto &[id, running] : running_) running.inTotals = false;
      return opened(mode_) + '}';
    case LabOperation::DraftTotals: return draftTotals();
    case LabOperation::RequestDrafts: return requestDrafts(arguments[0]);
  }
  return error("lab_unsupported", "this engine has no such lab operation");
}

std::string Lab::setMode(uint64_t value, const TraceSwitch &trace) {
  if (value > static_cast<uint64_t>(ExpertTraceMode::Tokens))
    return error("lab_unsupported", "this engine has no such expert trace mode");
  const auto mode = static_cast<ExpertTraceMode>(value);
  const bool on = mode != ExpertTraceMode::Off;
  if (on != (mode_ != ExpertTraceMode::Off))
    if (const auto refused = trace(on)) return error("lab_no_memory", *refused);
  // A request that runs now would hold only its rows from here on.
  if (mode != mode_)
    for (auto &[id, running] : running_) {
      running.experts.reset();
      if (running.tokens) drop(*running.tokens);
      running.tokens.reset();
    }
  mode_ = mode;
  keeping_ = true;
  return opened(mode_) + '}';
}

namespace {

template <class Experts> void rowFields(std::string &out, const Experts &experts) {
  field(out, "prompt_rows", experts.prompt.rows);
  field(out, "generated_rows", experts.generated.rows);
  field(out, "replayed_rows", experts.replayed);
}

template <class Experts> void useFields(std::string &out, const Experts &experts) {
  for (const auto &[key, use] : {std::pair{"prompt", &experts.prompt}, std::pair{"generated", &experts.generated}}) {
    out.append(",\"").append(key).append("\":{\"counts\":");
    layerLists(out, use->counts);
    out += ",\"share\":";
    layerLists(out, use->share);
    out += '}';
  }
}

template <class Request> std::string entry(const Request &request) {
  std::string out = "{\"request_id\":";
  append(out, request.id);
  out += request.experts ? ",\"counted\":true" : ",\"counted\":false";
  if (request.experts) rowFields(out, *request.experts);
  return out + '}';
}

} // namespace

std::string Lab::totals() const {
  Experts sum = totals_;
  for (const auto &[id, running] : running_)
    if (running.experts && running.inTotals) sum.add(*running.experts);
  std::string out = opened(mode_);
  field(out, "requests", sum.requests);
  rowFields(out, sum);
  useFields(out, sum);
  return out + '}';
}

std::string Lab::kept() const {
  std::string out = opened(mode_) + ",\"requests\":[";
  for (const Request &request : kept_) {
    if (&request != &kept_.front()) out += ',';
    out += entry(request);
  }
  return out + "]}";
}

void Lab::appendTokens(std::string &out, const Request &request, uint64_t from, uint64_t count) const {
  if (!request.tokens) {
    out += "null";
    return;
  }
  const auto &words = request.tokens->words;
  const uint64_t available = words.size() / tokenWords();
  from = std::min(from, available);
  count = std::min({count, tokensPerPage, available - from});
  out += "{\"from\":";
  append(out, from);
  field(out, "count", count);
  field(out, "available", available);
  out += request.tokens->complete ? ",\"complete\":true" : ",\"complete\":false";
  out += ",\"entries\":[";
  for (uint64_t index = from; index < from + count; ++index) {
    const auto row = words.begin() + static_cast<ptrdiff_t>(index * tokenWords());
    out += index == from ? "{\"index\":" : ",{\"index\":";
    append(out, index);
    field(out, "token", uint64_t{row[0]} | uint64_t{row[1]} << 16);
    for (const bool shares : {false, true}) {
      out += shares ? "]],\"share\":[[" : ",\"experts\":[[";
      for (size_t i = 0; i < size_t{layers_} * LATENT_ROUTES; ++i) {
        if (i) out += i % LATENT_ROUTES ? "," : "],[";
        const uint16_t value =
            row[static_cast<ptrdiff_t>(2 + (i / LATENT_ROUTES * 2 + shares) * LATENT_ROUTES + i % LATENT_ROUTES)];
        if (shares) append(out, value / kShareSteps, kTokenShareDigits);
        else if (value == kNoExpert) out += "null";
        else append(out, uint64_t{value});
      }
    }
    out += "]]}";
  }
  out += "]}";
}

std::string Lab::request(uint64_t id, uint64_t from, uint64_t count) const {
  const auto found = std::ranges::find(kept_, id, &Request::id);
  if (found == kept_.end()) return error("request_not_kept", "the engine no longer keeps this request, or never did");
  std::string out = opened(mode_) + ",\"request\":" + entry(*found);
  if (count) {
    out += ",\"tokens\":";
    appendTokens(out, *found, from, count);
  } else if (found->experts) useFields(out, *found->experts);
  else out += ",\"prompt\":null,\"generated\":null";
  return out + '}';
}

namespace {

template <class Drafts> std::string draftFields(const Drafts &drafts) {
  std::string out = "\"drafts\":{";
  constexpr std::array<std::string_view, 3> sources = {"head", "lookup", "model"};
  static_assert(sources.size() == std::tuple_size_v<Drafts>);
  for (size_t i = 0; i < sources.size(); ++i) {
    const auto &use = drafts[i];
    out.append(i ? ",\"" : "\"").append(sources[i]).append("\":{\"checks\":");
    append(out, use.checks);
    field(out, "drafted", use.drafted);
    field(out, "accepted", use.accepted);
    for (const auto &[name, places] : {std::pair{"all_accepted", &use.allAccepted}, std::pair{"rejected", &use.rejected},
                                       std::pair{"rejected_outside_list", &use.outsideList},
                                       std::pair{"stopped", &use.stopped}}) {
      out.append(",\"").append(name).append("\":[");
      for (size_t place = 0; place < places->size(); ++place) {
        if (place) out += ',';
        append(out, (*places)[place]);
      }
      out += ']';
    }
    field(out, "failed", use.failed);
    out += '}';
  }
  return out + '}';
}

} // namespace

std::string Lab::draftTotals() const {
  std::string out = "{\"draft_list\":";
  if (draftList_) {
    out += "{\"rows\":";
    append(out, uint64_t{draftList_->rows});
    field(out, "changed", draftList_->changed);
    // As text: a JSON number holds 53 bits.
    char hash[17];
    std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(draftList_->hash));
    out.append(",\"hash\":\"").append(hash).append("\"");
    field(out, "ring_rows", draftList_->ringRows);
    out += "},";
  } else out += "null,";
  return out + draftFields(draftTotals_) + '}';
}

std::string Lab::requestDrafts(uint64_t id) const {
  const auto found = std::ranges::find(kept_, id, &Request::id);
  if (found == kept_.end()) return error("request_not_kept", "the engine no longer keeps this request, or never did");
  return '{' + draftFields(found->drafts) + '}';
}

} // namespace splash::model
