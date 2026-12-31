// MIT License
//
// Copyright (c) 2026 Miguel Ángel González Santamarta
// Copyright (c) 2026 Alejandro González Cantón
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

#ifndef LLAMA_ROS__REQUEST_HANDLER_HPP
#define LLAMA_ROS__REQUEST_HANDLER_HPP

#include <functional>
#include <string>
#include <vector>

#include "common.h"
#include "llama.h"

#include "llama_ros/types.hpp"

namespace llama_utils {
struct ChatCompletionsContext;
}

namespace llama_ros {

// Forward declarations
class ServerSlot;
class Llama;
struct CompletionOutput;

/**
 * @brief Base interface for request handlers.
 *
 * This provides a common interface for different types of request handlers
 * (embeddings, reranking, completion, etc.).
 */
class RequestHandler {
public:
  /**
   * @brief Constructor for RequestHandler.
   *
   * @param llama Pointer to the Llama instance that owns this handler.
   */
  explicit RequestHandler(Llama *llama) : llama_(llama) {}

  /**
   * @brief Virtual destructor.
   */
  virtual ~RequestHandler() = default;

protected:
  /// @brief Llama instance that owns this handler.
  Llama *llama_;

  // Declare friendship with Llama to access protected members
  friend class Llama;
};

/**
 * @brief Handles embedding generation requests.
 */
class EmbeddingRequestHandler : public RequestHandler {
public:
  /**
   * @brief Constructor for EmbeddingRequestHandler.
   *
   * @param llama Pointer to the Llama instance that owns this handler.
   */
  explicit EmbeddingRequestHandler(Llama *llama) : RequestHandler(llama) {}

  /**
   * @brief Prepares a slot for embedding generation.
   *
   * @param input_prompt The input text to generate embeddings for.
   * @param slot The slot to prepare.
   */
  void handle(const std::string &input_prompt, ServerSlot *slot);

private:
  /**
   * @brief Truncates a token sequence to the given limit.
   *
   * @param tokens Input tokens.
   * @param limit_size Maximum number of tokens to keep.
   * @param add_eos Whether to append EOS when missing.
   * @return The truncated token sequence.
   */
  std::vector<llama_token>
  truncate_tokens(const std::vector<llama_token> &tokens, int limit_size,
                  bool add_eos = true);
};

/**
 * @brief Handles reranking requests.
 */
class RerankRequestHandler : public RequestHandler {
public:
  /**
   * @brief Constructor for RerankRequestHandler.
   *
   * @param llama Pointer to the Llama instance that owns this handler.
   */
  explicit RerankRequestHandler(Llama *llama) : RequestHandler(llama) {}

  /**
   * @brief Prepares a slot for reranking.
   *
   * @param query The query string.
   * @param document The document string to rank.
   * @param slot The slot to prepare.
   */
  void handle(const std::string &query, const std::string &document,
              ServerSlot *slot);

private:
  /**
   * @brief Truncates a token sequence to the given limit.
   *
   * @param tokens Input tokens.
   * @param limit_size Maximum number of tokens to keep.
   * @param add_eos Whether to append EOS when missing.
   * @return The truncated token sequence.
   */
  std::vector<llama_token>
  truncate_tokens(const std::vector<llama_token> &tokens, int limit_size,
                  bool add_eos = true);
};

/**
 * @brief Handles decision evaluation requests.
 */
class DecisionRequestHandler : public RequestHandler {
public:
  /**
   * @brief Constructor for DecisionRequestHandler.
   *
   * @param llama Pointer to the Llama instance that owns this handler.
   */
  explicit DecisionRequestHandler(Llama *llama) : RequestHandler(llama) {}

  /**
   * @brief Prepares a slot for decision evaluation from a token prompt.
   *
   * @param tokens The tokenized decision prompt.
   * @param meta Where to read the model output of each option.
   * @param slot The slot to prepare.
   */
  void handle(const std::vector<llama_token> &tokens,
              const DecisionTaskMeta &meta, ServerSlot *slot);

  /**
   * @brief Prepares a slot whose prompt tokens were already filled in
   * (multimodal path).
   *
   * @param meta Where to read the model output of each option.
   * @param slot The slot to prepare.
   */
  void handle_prefilled(const DecisionTaskMeta &meta, ServerSlot *slot);
};

/**
 * @brief Handles text completion requests.
 */
class CompletionRequestHandler : public RequestHandler {
public:
  /**
   * @brief Constructor for CompletionRequestHandler.
   *
   * @param llama Pointer to the Llama instance that owns this handler.
   */
  explicit CompletionRequestHandler(Llama *llama) : RequestHandler(llama) {}

  /**
   * @brief Prepares a slot for text completion.
   *
   * @param input_prompt The input prompt.
   * @param slot The slot to prepare.
   * @param sparams Sampling parameters.
   * @param callback Callback for streaming results.
   * @param stop Stop sequences.
   * @param reset Whether to reset the slot.
   */
  void handle(const std::string &input_prompt, ServerSlot *slot,
              common_params_sampling sparams,
              std::function<void(CompletionOutput, ServerSlot *)> callback,
              std::vector<std::string> stop, bool reset);
};

/**
 * @brief Handles chat completion requests.
 */
class ChatCompletionRequestHandler : public RequestHandler {
public:
  /**
   * @brief Constructor for ChatCompletionRequestHandler.
   *
   * @param llama Pointer to the Llama instance that owns this handler.
   */
  explicit ChatCompletionRequestHandler(Llama *llama) : RequestHandler(llama) {}

  /**
   * @brief Prepares a slot for chat completion.
   *
   * @param chat_context The chat context containing messages and parameters.
   * @param slot The slot to prepare.
   * @param callback Callback for streaming results.
   */
  void handle(llama_utils::ChatCompletionsContext chat_context,
              ServerSlot *slot,
              std::function<void(CompletionOutput, ServerSlot *)> callback);
};

} // namespace llama_ros

#endif // LLAMA_ROS__REQUEST_HANDLER_HPP
