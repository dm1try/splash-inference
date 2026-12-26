#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/LatentExperts.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace splash::model {

// What the kernels scale a row's LATENT_ROUTES route weights to add up to (latent_routes, latent_routes_group).
constexpr float kRoutedScale = 3.16F;

// Consecutive rows of one sequence, as routed in each layer: a layer's picks start `layerStride` entries after the last
// layer's, and a row holds LATENT_ROUTES of them.
struct RoutedRows final {
  uint32_t position = 0;
  uint32_t rows = 0;
  const uint32_t *experts = nullptr;
  const float *weights = nullptr;
  uint64_t layerStride = 0;
};

// Where the routed layers of a command leave their picks and weights, a place for each layer and prefill chunk, so that
// they can be read when the command has ended.
class RouteSlots final {
public:
  RouteSlots(metal::MetalBackend &backend, uint32_t layers, uint32_t chunks, uint32_t rows)
      : backend_(backend), layers_(layers), rows_(rows),
        experts_(backend.allocateBuffer(bytes(layers, chunks, rows) / 2, metal::BufferStorage::Shared, "expert trace ids")),
        weights_(
            backend.allocateBuffer(bytes(layers, chunks, rows) / 2, metal::BufferStorage::Shared, "expert trace weights")) {}

  // Of the ids and the weights, 4 bytes each.
  [[nodiscard]] static constexpr uint64_t bytes(uint32_t layers, uint32_t chunks, uint32_t rows) noexcept {
    return uint64_t{layers} * chunks * rows * LATENT_ROUTES * 8;
  }
  [[nodiscard]] metal::MetalBuffer experts(uint32_t layer, uint32_t chunk) const { return slot(experts_, layer, chunk); }
  [[nodiscard]] metal::MetalBuffer weights(uint32_t layer, uint32_t chunk) const { return slot(weights_, layer, chunk); }
  [[nodiscard]] RoutedRows read(uint32_t chunk, uint32_t row, uint32_t rows, uint32_t position) const noexcept {
    const uint64_t entry = (uint64_t{chunk} * layers_ * rows_ + row) * LATENT_ROUTES;
    return {position, rows, static_cast<const uint32_t *>(experts_.contents()) + entry,
            static_cast<const float *>(weights_.contents()) + entry, uint64_t{rows_} * LATENT_ROUTES};
  }

private:
  [[nodiscard]] metal::MetalBuffer slot(const metal::MetalBuffer &buffer, uint32_t layer, uint32_t chunk) const {
    const uint64_t slotBytes = uint64_t{rows_} * LATENT_ROUTES * 4;
    return backend_.view(buffer, (uint64_t{chunk} * layers_ + layer) * slotBytes, slotBytes);
  }

  metal::MetalBackend &backend_;
  uint32_t layers_, rows_;
  metal::MetalBuffer experts_, weights_;
};

// Which rows of the last command are whose, and the slots it wrote. It holds them, so a change of slots takes effect at
// the next command and never under a running one.
class RouteTrace final {
public:
  // From the next command on; none stops tracing.
  void use(std::shared_ptr<const RouteSlots> slots) noexcept { next_ = std::move(slots); }
  void beginCommand() {
    current_ = next_;
    spans_.clear();
  }
  [[nodiscard]] const RouteSlots *slots() const noexcept { return current_.get(); }
  void add(uint32_t lane, uint32_t chunk, uint32_t row, uint32_t rows, uint32_t position) {
    if (current_) spans_.push_back({lane, chunk, row, rows, position});
  }
  // The lane's rows of the ended command, in the order of their positions: its first `limit` ones.
  template <class Visitor> void visit(uint32_t lane, uint32_t limit, Visitor &&visitor) const {
    if (!current_) return;
    for (const Span &span : spans_) {
      if (span.lane != lane || !limit) continue;
      const uint32_t rows = std::min(span.rows, limit);
      limit -= rows;
      visitor(current_->read(span.chunk, span.row, rows, span.position));
    }
  }

private:
  struct Span {
    uint32_t lane, chunk, row, rows, position;
  };
  std::shared_ptr<const RouteSlots> next_, current_;
  std::vector<Span> spans_;
};

} // namespace splash::model
