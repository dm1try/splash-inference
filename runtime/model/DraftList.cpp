#include "model/DraftList.hpp"

#include "StderrLine.hpp"
#include "ops/HybridText.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace splash::model {

DraftListInfo::DraftListInfo(std::span<const uint32_t> tokens) : rows(static_cast<uint32_t>(tokens.size())) {
  for (uint32_t row = 0; row < rows; ++row) {
    changed += tokens[row] != row;
    for (uint32_t byte = 0; byte < 4; ++byte) hash = (hash ^ (tokens[row] >> (8 * byte) & 0xFF)) * 0x100000001b3ULL;
  }
}

DraftList DraftList::parse(std::string_view text, uint32_t vocabulary) {
  std::vector<uint32_t> tokens;
  tokens.reserve(TEXT_PROXY_BASE_ROWS);
  std::vector<bool> seen(vocabulary);
  while (!text.empty()) {
    const auto refuse = [&](std::string_view why) {
      throw std::invalid_argument("line " + std::to_string(tokens.size() + 1) + " " + std::string(why));
    };
    const std::string_view line = text.substr(0, text.find('\n'));
    text.remove_prefix(std::min(text.size(), line.size() + 1));
    uint32_t token = 0;
    const auto [end, failed] = std::from_chars(line.data(), line.data() + line.size(), token);
    if (failed != std::errc{} || end != line.data() + line.size()) refuse("is not a token id");
    if (token >= vocabulary) refuse("is past the vocabulary");
    if (tokens.size() == TEXT_PROXY_BASE_ROWS) refuse("is one too many");
    if (tokens.size() < fixedRows && token != tokens.size()) refuse("moves a control token");
    if (seen[token]) refuse("repeats a token");
    seen[token] = true;
    tokens.push_back(token);
  }
  if (tokens.size() != TEXT_PROXY_BASE_ROWS)
    throw std::invalid_argument(std::to_string(tokens.size()) + " lines, not " + std::to_string(TEXT_PROXY_BASE_ROWS));
  return DraftList(std::move(tokens));
}

std::optional<DraftList> DraftList::fromEnvironment(uint32_t vocabulary) {
  const char *path = std::getenv("SPLASH_LAB_DRAFT_LIST");
  if (!path || !*path) return {};
  if (const char *lab = std::getenv("SPLASH_LAB"); !lab || std::string_view(lab) != "1") {
    logWarning("SPLASH_LAB_DRAFT_LIST does nothing without SPLASH_LAB=1.");
    return {};
  }
  std::ifstream file(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), {}};
  if (!file) throw std::invalid_argument("SPLASH_LAB_DRAFT_LIST cannot be read: " + std::string(path));
  try {
    return parse(text, vocabulary);
  } catch (const std::invalid_argument &error) {
    throw std::invalid_argument("SPLASH_LAB_DRAFT_LIST " + std::string(path) + ": " + error.what());
  }
}

void packDraftList(metal::MetalBackend &backend, const ops::HybridText &text, const ops::TextMatrix &head,
                   const ops::ProxyDraftHead &proxy, const metal::MetalBuffer &pairs,
                   std::span<const uint32_t> tokens) {
  auto *pair = static_cast<uint32_t *>(pairs.contents());
  const auto most = static_cast<uint32_t>(pairs.sizeBytes() / (2 * sizeof(uint32_t)));
  uint32_t count = 0;
  const auto pack = [&] {
    if (!count) return;
    metal::CommandGraph graph(8);
    text.packProxyRows(graph, head, proxy, pairs, std::exchange(count, 0));
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  };
  for (uint32_t row = 0; row < tokens.size(); ++row) {
    if (tokens[row] == row) continue;
    pair[2 * count] = row;
    pair[2 * count + 1] = tokens[row];
    if (++count == most) pack();
  }
  pack();
  if (!std::ranges::equal(tokens, std::span(static_cast<const uint32_t *>(proxy.dv2v.contents()), tokens.size())))
    throw std::runtime_error("the draft head's rows do not hold the draft list");
}

} // namespace splash::model
