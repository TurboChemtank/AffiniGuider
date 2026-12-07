// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace diskann
{

template <typename T> class AbstractDataStore;

// Compact L2 bounds used by read-only OR graph traversal.
class L2SearchBounds
{
  public:
    struct Query
    {
        std::vector<uint8_t> codes;
        int32_t squared_norm = 0;
        float error = 0;
    };

    void build(const AbstractDataStore<float> &store, size_t count, uint32_t threads);
    bool prepare(const float *vector, Query &query) const;
    void remove_outside(const Query &query, float squared_radius, std::vector<uint32_t> &ids) const;

  private:
    struct Row
    {
        int32_t adjusted_norm = 0;
        float error = 0;
    };

    size_t _stride = 0;
    float _step = 1;
    float _radius_margin = 1;
    bool _vnni = false;
    std::vector<float> _center;
    std::vector<int8_t> _codes;
    std::vector<Row> _rows;
};

} // namespace diskann
