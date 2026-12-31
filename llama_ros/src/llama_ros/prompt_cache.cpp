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

#include "llama_ros/prompt_cache.hpp"
#include "llama_utils/logs.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

namespace llama_ros {

namespace {

constexpr uint32_t DISK_CACHE_MAGIC = 0x43415250; // "PRAC"
constexpr uint32_t DISK_CACHE_VERSION = 1;

/**
 * @brief On-disk header of one persisted prompt cache entry.
 */
struct DiskCacheHeader {
  /// @brief File magic identifier.
  uint32_t magic = DISK_CACHE_MAGIC;

  /// @brief File format version.
  uint32_t version = DISK_CACHE_VERSION;

  /// @brief Number of stored tokens.
  uint64_t n_tokens = 0;

  /// @brief Token count recorded in the checkpoint state.
  int64_t state_n_tokens = 0;

  /// @brief Minimum checkpoint position.
  int32_t pos_min = 0;

  /// @brief Maximum checkpoint position.
  int32_t pos_max = 0;

  /// @brief Size of the target state data in bytes.
  uint64_t size_tgt = 0;

  /// @brief Size of the draft state data in bytes.
  uint64_t size_dft = 0;

  /// @brief Size of the speculative state data in bytes.
  uint64_t size_spec = 0;
};

/**
 * @brief Computes the FNV-1a hash of a byte range.
 *
 * @param data Input bytes.
 * @param size Number of bytes.
 * @param hash Optional initial hash value.
 * @return Resulting hash value.
 */
uint64_t fnv1a(const void *data, size_t size,
               uint64_t hash = 1469598103934665603ULL) {
  const auto *bytes = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

/**
 * @brief Formats a 64-bit hash as 16 lowercase hexadecimal characters.
 *
 * @param value Hash value.
 * @return Hexadecimal string representation.
 */
std::string hex64(uint64_t value) {
  static const char hex[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[i] = hex[value & 0xf];
    value >>= 4;
  }
  return out;
}

/**
 * @brief Hashes a string to a 16-character hexadecimal identifier.
 *
 * @param value Input string.
 * @return Hexadecimal hash.
 */
std::string hash_string(const std::string &value) {
  return hex64(fnv1a(value.data(), value.size()));
}

/**
 * @brief Hashes a compatibility id and token sequence.
 *
 * @param compat Compatibility identifier.
 * @param tokens Token sequence.
 * @return Hexadecimal hash used for the cache file name.
 */
std::string hash_tokens(const std::string &compat,
                        const std::vector<llama_token> &tokens) {
  uint64_t hash = fnv1a(compat.data(), compat.size());
  hash = fnv1a(tokens.data(), tokens.size() * sizeof(llama_token), hash);
  return hex64(hash);
}

/**
 * @brief Reads a persisted prompt cache entry from disk.
 *
 * @param path Cache file path.
 * @param entry Output entry populated on success.
 * @param read_state Whether to also read the stored state data.
 * @return True when the file could be read and validated.
 */
bool read_disk_entry(const std::filesystem::path &path, PromptCacheEntry *entry,
                     bool read_state) {
  std::error_code ec;
  const auto file_size = std::filesystem::file_size(path, ec);
  if (ec || file_size < sizeof(DiskCacheHeader)) {
    return false;
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return false;
  }

  DiskCacheHeader header;
  in.read(reinterpret_cast<char *>(&header), sizeof(header));
  if (!in || header.magic != DISK_CACHE_MAGIC ||
      header.version != DISK_CACHE_VERSION) {
    return false;
  }

  const uint64_t tokens_bytes =
      header.n_tokens * static_cast<uint64_t>(sizeof(llama_token));
  const uint64_t state_bytes =
      header.size_tgt + header.size_dft + header.size_spec;
  if (tokens_bytes > file_size || state_bytes > file_size ||
      sizeof(header) + tokens_bytes + state_bytes != file_size) {
    return false;
  }

  PromptCacheEntry tmp;
  tmp.tokens.resize(static_cast<size_t>(header.n_tokens));
  in.read(reinterpret_cast<char *>(tmp.tokens.data()),
          static_cast<std::streamsize>(tokens_bytes));
  if (!in) {
    return false;
  }

  if (read_state) {
    tmp.state.n_tokens = header.state_n_tokens;
    tmp.state.pos_min = header.pos_min;
    tmp.state.pos_max = header.pos_max;
    tmp.state.data_tgt.resize(static_cast<size_t>(header.size_tgt));
    tmp.state.data_dft.resize(static_cast<size_t>(header.size_dft));
    tmp.state.data_spec.resize(static_cast<size_t>(header.size_spec));
    if (header.size_tgt > 0) {
      in.read(reinterpret_cast<char *>(tmp.state.data_tgt.data()),
              static_cast<std::streamsize>(header.size_tgt));
    }
    if (header.size_dft > 0) {
      in.read(reinterpret_cast<char *>(tmp.state.data_dft.data()),
              static_cast<std::streamsize>(header.size_dft));
    }
    if (header.size_spec > 0) {
      in.read(reinterpret_cast<char *>(tmp.state.data_spec.data()),
              static_cast<std::streamsize>(header.size_spec));
    }
    if (!in) {
      return false;
    }
    *entry = std::move(tmp);
  } else {
    entry->tokens = std::move(tmp.tokens);
  }
  return true;
}

} // namespace

size_t common_prefix_len(const std::vector<llama_token> &a,
                         const std::vector<llama_token> &b) {
  const size_t max_check = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < max_check && a[i] == b[i] && b[i] != LLAMA_TOKEN_NULL) {
    i++;
  }
  return i;
}

PromptCache::PromptCache(int32_t limit_mib, size_t limit_tokens,
                         std::string disk_path, int32_t disk_limit_mib,
                         int32_t disk_min_tokens, std::string compat) {
  if (limit_mib < 0) {
    this->limit_bytes_ = SIZE_MAX;
  } else {
    this->limit_bytes_ = static_cast<size_t>(limit_mib) * 1024 * 1024;
  }
  this->limit_tokens_ = limit_tokens;

  if (!disk_path.empty() && this->enabled()) {
    std::error_code ec;
    std::filesystem::create_directories(disk_path, ec);
    if (!ec || std::filesystem::is_directory(disk_path, ec)) {
      this->disk_path_ = std::move(disk_path);
      this->disk_limit_bytes_ =
          disk_limit_mib < 0
              ? 0
              : static_cast<size_t>(disk_limit_mib) * 1024 * 1024;
      this->disk_min_tokens_ = std::max(0, disk_min_tokens);
      this->disk_compat_ = std::move(compat);
      this->disk_enabled_ = true;
    } else {
      LLAMA_LOG_WARN("disk prompt cache directory '%s' is not usable",
                     disk_path.c_str());
    }
  }
}

size_t PromptCache::size_bytes() const {
  size_t res = 0;
  for (const auto &entry : this->entries_) {
    res += entry.size_bytes();
  }
  return res;
}

size_t PromptCache::n_tokens() const {
  size_t res = 0;
  for (const auto &entry : this->entries_) {
    res += entry.tokens.size();
  }
  return res;
}

PromptCacheEntry *PromptCache::alloc(const std::vector<llama_token> &tokens) {
  if (!this->enabled() || tokens.empty()) {
    return nullptr;
  }

  // skip if the new prompt is already fully contained in an entry
  for (const auto &entry : this->entries_) {
    if (common_prefix_len(entry.tokens, tokens) == tokens.size()) {
      return nullptr;
    }
  }

  // drop obsolete entries fully contained in the new prompt
  for (auto it = this->entries_.begin(); it != this->entries_.end();) {
    if (common_prefix_len(it->tokens, tokens) == it->tokens.size()) {
      it = this->entries_.erase(it);
    } else {
      ++it;
    }
  }

  this->entries_.push_back(
      PromptCacheEntry{tokens, common_prompt_checkpoint{}});
  return &this->entries_.back();
}

const PromptCacheEntry *
PromptCache::find_best_prefix(const std::vector<llama_token> &tokens) const {
  if (!this->enabled() || tokens.empty()) {
    return nullptr;
  }

  const PromptCacheEntry *best = nullptr;
  for (const auto &entry : this->entries_) {
    if (entry.tokens.empty() || entry.tokens.size() >= tokens.size() ||
        common_prefix_len(entry.tokens, tokens) != entry.tokens.size()) {
      continue;
    }

    if (best == nullptr || entry.tokens.size() > best->tokens.size()) {
      best = &entry;
    }
  }

  return best;
}

const PromptCacheEntry *
PromptCache::find_best(const std::vector<llama_token> &tokens) const {
  if (!this->enabled() || tokens.empty()) {
    return nullptr;
  }

  const PromptCacheEntry *best = nullptr;
  float best_keep = -1.0f;
  float best_sim = -1.0f;

  for (const auto &entry : this->entries_) {
    if (entry.tokens.empty()) {
      continue;
    }

    const size_t lcp = common_prefix_len(entry.tokens, tokens);
    const float keep =
        static_cast<float>(lcp) / static_cast<float>(entry.tokens.size());
    const float sim =
        static_cast<float>(lcp) / static_cast<float>(tokens.size());

    // don't trash large prompts
    if (keep < 0.25f) {
      continue;
    }

    if (keep > best_keep && sim > best_sim) {
      best = &entry;
      best_keep = keep;
      best_sim = sim;
    }
  }

  return best;
}

void PromptCache::erase(const PromptCacheEntry *entry) {
  if (entry == nullptr) {
    return;
  }

  for (auto it = this->entries_.begin(); it != this->entries_.end(); ++it) {
    if (&*it == entry) {
      this->entries_.erase(it);
      return;
    }
  }
}

void PromptCache::update() {
  if (!this->enabled()) {
    return;
  }

  while (!this->entries_.empty() && this->size_bytes() > this->limit_bytes_) {
    this->save_to_disk(this->entries_.front());
    this->entries_.pop_front();
  }

  if (this->limit_tokens_ > 0) {
    while (!this->entries_.empty() && this->n_tokens() > this->limit_tokens_) {
      this->save_to_disk(this->entries_.front());
      this->entries_.pop_front();
    }
  }
}

bool PromptCache::save_to_disk(const PromptCacheEntry &entry) const {
  if (!this->disk_enabled_ || entry.tokens.empty() || entry.state.empty() ||
      entry.tokens.size() < static_cast<size_t>(this->disk_min_tokens_)) {
    return false;
  }

  DiskCacheHeader header;
  header.n_tokens = entry.tokens.size();
  header.state_n_tokens = entry.state.n_tokens;
  header.pos_min = entry.state.pos_min;
  header.pos_max = entry.state.pos_max;
  header.size_tgt = entry.state.data_tgt.size();
  header.size_dft = entry.state.data_dft.size();
  header.size_spec = entry.state.data_spec.size();

  const uint64_t tokens_bytes =
      header.n_tokens * static_cast<uint64_t>(sizeof(llama_token));
  const uint64_t size_file = sizeof(header) + tokens_bytes + header.size_tgt +
                             header.size_dft + header.size_spec;
  if (this->disk_limit_bytes_ > 0 && size_file > this->disk_limit_bytes_) {
    return false;
  }

  const std::string compat_hash = hash_string(this->disk_compat_);
  const std::string name = compat_hash + "-" +
                           hash_tokens(this->disk_compat_, entry.tokens) +
                           ".cache";
  const std::filesystem::path dir(this->disk_path_);
  const std::filesystem::path path = dir / name;
  std::filesystem::path path_tmp = dir / (name + ".tmp");

  {
    std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      return false;
    }
    out.write(reinterpret_cast<const char *>(&header), sizeof(header));
    out.write(reinterpret_cast<const char *>(entry.tokens.data()),
              static_cast<std::streamsize>(tokens_bytes));
    if (header.size_tgt > 0) {
      out.write(reinterpret_cast<const char *>(entry.state.data_tgt.data()),
                static_cast<std::streamsize>(header.size_tgt));
    }
    if (header.size_dft > 0) {
      out.write(reinterpret_cast<const char *>(entry.state.data_dft.data()),
                static_cast<std::streamsize>(header.size_dft));
    }
    if (header.size_spec > 0) {
      out.write(reinterpret_cast<const char *>(entry.state.data_spec.data()),
                static_cast<std::streamsize>(header.size_spec));
    }
    out.flush();
    if (!out) {
      out.close();
      std::error_code ec;
      std::filesystem::remove(path_tmp, ec);
      return false;
    }
  }

  std::error_code ec;
  std::filesystem::permissions(path_tmp,
                               std::filesystem::perms::owner_read |
                                   std::filesystem::perms::owner_write,
                               std::filesystem::perm_options::replace, ec);
  std::filesystem::rename(path_tmp, path, ec);
  if (ec) {
    std::filesystem::remove(path_tmp, ec);
    return false;
  }

  if (this->disk_limit_bytes_ > 0) {
    const std::string prefix = compat_hash + "-";
    std::vector<
        std::pair<std::filesystem::file_time_type, std::filesystem::path>>
        files;
    size_t total = 0;
    for (const auto &file : std::filesystem::directory_iterator(dir, ec)) {
      if (!file.is_regular_file(ec)) {
        continue;
      }
      const std::string file_name = file.path().filename().string();
      if (file_name.rfind(prefix, 0) != 0 || file_name.size() < 6 ||
          file_name.compare(file_name.size() - 6, 6, ".cache") != 0) {
        continue;
      }
      const auto size = file.file_size(ec);
      if (ec) {
        continue;
      }
      total += static_cast<size_t>(size);
      files.emplace_back(file.last_write_time(ec), file.path());
    }
    std::sort(files.begin(), files.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &[time, file_path] : files) {
      (void)time;
      if (total <= this->disk_limit_bytes_) {
        break;
      }
      if (file_path == path) {
        continue;
      }
      const auto size = std::filesystem::file_size(file_path, ec);
      std::filesystem::remove(file_path, ec);
      if (!ec && size <= total) {
        total -= static_cast<size_t>(size);
      }
    }
  }

  return true;
}

std::optional<PromptCacheEntry>
PromptCache::find_best_on_disk(const std::vector<llama_token> &tokens,
                               bool full_prefix_only) const {
  if (!this->disk_enabled_ || tokens.empty()) {
    return std::nullopt;
  }

  const std::filesystem::path dir(this->disk_path_);
  const std::string prefix = hash_string(this->disk_compat_) + "-";
  std::optional<std::filesystem::path> best_path;
  size_t best_size = 0;
  float best_keep = -1.0f;
  float best_sim = -1.0f;
  std::error_code ec;

  for (const auto &file : std::filesystem::directory_iterator(dir, ec)) {
    if (!file.is_regular_file(ec)) {
      continue;
    }
    const std::string name = file.path().filename().string();
    if (name.rfind(prefix, 0) != 0 || name.size() < 6 ||
        name.compare(name.size() - 6, 6, ".cache") != 0) {
      continue;
    }

    PromptCacheEntry entry;
    if (!read_disk_entry(file.path(), &entry, false) || entry.tokens.empty()) {
      continue;
    }

    if (full_prefix_only) {
      if (entry.tokens.size() >= tokens.size() ||
          common_prefix_len(entry.tokens, tokens) != entry.tokens.size()) {
        continue;
      }
      if (!best_path || entry.tokens.size() > best_size) {
        best_path = file.path();
        best_size = entry.tokens.size();
      }
      continue;
    }

    const size_t lcp = common_prefix_len(entry.tokens, tokens);
    if (lcp == 0) {
      continue;
    }
    const float keep =
        static_cast<float>(lcp) / static_cast<float>(entry.tokens.size());
    const float sim =
        static_cast<float>(lcp) / static_cast<float>(tokens.size());
    if (keep < 0.25f) {
      continue;
    }
    if (keep > best_keep && sim > best_sim) {
      best_path = file.path();
      best_keep = keep;
      best_sim = sim;
    }
  }

  if (!best_path) {
    return std::nullopt;
  }

  PromptCacheEntry entry;
  if (!read_disk_entry(*best_path, &entry, true)) {
    return std::nullopt;
  }
  return entry;
}

} // namespace llama_ros
