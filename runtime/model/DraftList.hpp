#pragma once

#include "metal/abi/LatentExperts.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::metal {
class MetalBackend;
class MetalBuffer;
} // namespace splash::metal

namespace splash::ops {
class HybridText;
struct ProxyDraftHead;
struct TextMatrix;
} // namespace splash::ops

namespace splash::model {

// What the built-in draft head can propose: which tokens its base rows hold, and its ring's size.
struct DraftListInfo final {
  explicit DraftListInfo(std::span<const uint32_t> tokens);
  uint32_t rows;
  // Those that hold another token than their own number.
  uint32_t changed = 0;
  uint32_t ringRows = TEXT_PROXY_CTX_ROWS;
  // FNV-1a over the tokens in row order, each as 4 bytes, the lowest first.
  uint64_t hash = 0xcbf29ce484222325ULL;
};

// The tokens of the built-in draft head's base rows, in row order, in place of the first TEXT_PROXY_BASE_ROWS ids
// (docs/lab.md).
class DraftList final {
public:
  // The control tokens keep their rows.
  static constexpr uint32_t fixedRows = 1000;

  // One id a line; std::invalid_argument with the line that breaks a rule.
  static DraftList parse(std::string_view text, uint32_t vocabulary);
  // The file SPLASH_LAB_DRAFT_LIST names, where SPLASH_LAB is 1; none without either. A bad file throws.
  static std::optional<DraftList> fromEnvironment(uint32_t vocabulary);

  [[nodiscard]] std::span<const uint32_t> tokens() const noexcept { return tokens_; }

private:
  explicit DraftList(std::vector<uint32_t> tokens) : tokens_(std::move(tokens)) {}
  std::vector<uint32_t> tokens_;
};

// Packs `tokens` into the head's first rows, which hold their own numbers, and waits for it. `pairs` is scratch.
void packDraftList(metal::MetalBackend &backend, const ops::HybridText &text, const ops::TextMatrix &head,
                   const ops::ProxyDraftHead &proxy, const metal::MetalBuffer &pairs, std::span<const uint32_t> tokens);

} // namespace splash::model
