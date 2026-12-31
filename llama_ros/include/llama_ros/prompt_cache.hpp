// MIT License
//
// Copyright (c) 2026 Miguel Ángel González Santamarta
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#ifndef LLAMA_ROS__PROMPT_CACHE_HPP
#define LLAMA_ROS__PROMPT_CACHE_HPP

#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <string>
#include <vector>

#include "common.h"

namespace llama_ros {

/**
 * @brief One cached prompt state, keyed by its token sequence.
 */
struct PromptCacheEntry {
  /// @brief Token sequence associated with this state.
  std::vector<llama_token> tokens;

  /// @brief Snapshot of the sequence state.
  common_prompt_checkpoint state;

  /// @brief Size of the stored state in bytes.
  size_t size_bytes() const { return this->state.size(); }
};

/**
 * @brief Byte-bounded host-RAM cache of prompt/sequence states, mirroring
 * llama.cpp's server prompt cache.
 */
class PromptCache {
public:
  /**
   * @param limit_mib Cache size limit in MiB (< 0 = unlimited, 0 = disabled).
   * @param limit_tokens Token limit (0 = unlimited).
   * @param disk_path Directory for the optional disk tier ("" = disabled).
   * @param disk_limit_mib Disk cache size limit in MiB (-1 = unlimited).
   * @param disk_min_tokens Minimum prompt tokens saved to disk.
   * @param compat Compatibility id: entries from another id are ignored.
   */
  explicit PromptCache(int32_t limit_mib, size_t limit_tokens = 0,
                       std::string disk_path = "", int32_t disk_limit_mib = -1,
                       int32_t disk_min_tokens = 1024, std::string compat = "");

  /// @brief Whether the RAM cache is enabled.
  bool enabled() const { return this->limit_bytes_ != 0; }

  /// @brief Whether the disk cache tier is enabled.
  bool disk_enabled() const { return this->disk_enabled_; }

  /// @brief Current RAM cache size in bytes.
  size_t size_bytes() const;

  /// @brief Total number of tokens held in the RAM cache.
  size_t n_tokens() const;

  /**
   * @brief Reserve a new cache entry for @p tokens, evicting obsolete and
   * oldest entries as needed. Returns nullptr when the cache is disabled, the
   * prompt is empty, or it is already contained in another entry.
   * The caller fills the returned entry's state and calls update().
   */
  PromptCacheEntry *alloc(const std::vector<llama_token> &tokens);

  /**
   * @brief Find the cached entry with the best overlap for @p tokens
   * (upstream f_keep/f_sim scoring, 0.25 minimum keep ratio).
   */
  const PromptCacheEntry *
  find_best(const std::vector<llama_token> &tokens) const;

  /**
   * @brief Find the longest cached entry that is a strict prefix of @p tokens.
   * Used when the model memory cannot be truncated to an arbitrary prefix, so
   * the whole cached sequence must be reusable as-is.
   */
  const PromptCacheEntry *
  find_best_prefix(const std::vector<llama_token> &tokens) const;

  /// @brief Remove a RAM cache entry.
  void erase(const PromptCacheEntry *entry);

  /// @brief Discard all cached RAM entries after an explicit reset.
  void clear() { this->entries_.clear(); }

  /**
   * @brief Evict oldest entries until both limits are respected. Evicted
   * entries are persisted to the disk tier when it is enabled.
   */
  void update();

  /// @brief Persist one RAM entry to the disk tier (subject to the minimum
  /// token count and size limit). Returns true when written.
  bool save_to_disk(const PromptCacheEntry &entry) const;

  /**
   * @brief Find the best matching entry in the disk tier for @p tokens.
   * @param full_prefix_only Only accept entries that are a strict prefix of
   * @p tokens (used for caches that cannot truncate to an arbitrary prefix).
   */
  std::optional<PromptCacheEntry>
  find_best_on_disk(const std::vector<llama_token> &tokens,
                    bool full_prefix_only) const;

private:
  /// @brief Cached entries, newest last.
  std::list<PromptCacheEntry> entries_;

  /// @brief RAM byte limit (0 = disabled, SIZE_MAX = unlimited).
  size_t limit_bytes_ = 0;

  /// @brief Token limit (0 = unlimited).
  size_t limit_tokens_ = 0;

  /// @brief Directory backing the optional disk tier.
  std::string disk_path_;

  /// @brief Disk byte limit (0 = no limit).
  size_t disk_limit_bytes_ = 0;

  /// @brief Minimum prompt tokens persisted to disk.
  int32_t disk_min_tokens_ = 0;

  /// @brief Compatibility identifier for persisted entries.
  std::string disk_compat_;

  /// @brief Whether the disk tier is enabled.
  bool disk_enabled_ = false;
};

/**
 * @brief Common prefix length of two token sequences, stopping at
 * LLAMA_TOKEN_NULL.
 */
size_t common_prefix_len(const std::vector<llama_token> &a,
                         const std::vector<llama_token> &b);

} // namespace llama_ros

#endif // LLAMA_ROS__PROMPT_CACHE_HPP
