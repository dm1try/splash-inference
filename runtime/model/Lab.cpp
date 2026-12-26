#include "model/Lab.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <string_view>
#include <utility>

namespace splash::model {
namespace {

// Seven digits keep a share's sum within 1e-6 of its rows at half the length of an exact double.
constexpr int kShareDigits = 7;

void append(std::string &out, uint64_t value) {
  char text[24];
  out.append(text, std::to_chars(text, text + sizeof(text), value).ptr);
}

void append(std::string &out, double value) {
  char text[32];
  out.append(text, std::to_chars(text, text + sizeof(text), value, std::chars_format::general, kShareDigits).ptr);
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
  try {
    Request request{.id = id, .promptTokens = promptTokens};
    if (mode_ != ExpertTraceMode::Off) request.experts.emplace(layers_).requests = 1;
    running_.insert_or_assign(id, std::move(request));
  } catch (...) {
    // Without the memory for its counters, a request is not kept.
  }
}

void Lab::count(uint64_t id, const RoutedRows &rows) noexcept {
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
}

void Lab::end(uint64_t id) noexcept {
  const auto found = running_.find(id);
  if (found == running_.end()) return;
  try {
    kept_.push_back(std::move(found->second));
    if (kept_.back().experts && kept_.back().inTotals) totals_.add(*kept_.back().experts);
    if (kept_.size() > keptRequests) kept_.pop_front();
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
    case LabOperation::RequestExperts: return request(arguments[0]);
    case LabOperation::ResetExpertTotals:
      totals_ = Experts(layers_);
      // The totals hold whole requests: one that runs now is left out of them.
      for (auto &[id, running] : running_) running.inTotals = false;
      return opened(mode_) + '}';
  }
  return error("lab_unsupported", "this engine has no such lab operation");
}

std::string Lab::setMode(uint64_t value, const TraceSwitch &trace) {
  if (value > static_cast<uint64_t>(ExpertTraceMode::Counts))
    return error("lab_unsupported", "this engine has no such expert trace mode");
  const auto mode = static_cast<ExpertTraceMode>(value);
  const bool on = mode != ExpertTraceMode::Off;
  if (on != (mode_ != ExpertTraceMode::Off))
    if (const auto refused = trace(on)) return error("lab_no_memory", *refused);
  // A request that runs now would hold only its rows from here on.
  if (mode != mode_)
    for (auto &[id, running] : running_) running.experts.reset();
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

std::string Lab::request(uint64_t id) const {
  const auto found = std::ranges::find(kept_, id, &Request::id);
  if (found == kept_.end()) return error("request_not_kept", "the engine no longer keeps this request, or never did");
  std::string out = opened(mode_) + ",\"request\":" + entry(*found);
  if (found->experts) useFields(out, *found->experts);
  else out += ",\"prompt\":null,\"generated\":null";
  return out + '}';
}

} // namespace splash::model
