// src/program/generate.cpp - the generate driver: it composes the components into a token.
//
//     embed_row(token)  ->  48 captured layer graphs (the CPU expert pool behind the doorbell)  ->
//     lm_head(R)        ->  sample        ->  embed_row(next)  ->  ...
//
// There is no tokenizer here: the prompt arrives as ids via `--tokens`, so a logit comparison against a reference runs
// on the same ids on both sides.

#include "basalt/core/start_refusal.hpp"
#include "generate/run.hpp"
#include "basalt/core/conversation_buffer.hpp"
#include <cstdlib>

int main(int argc, char** argv) {
    if (std::getenv("STAGEHAND_KV_CHANNEL")) basalt::core::required_conversation_lock = &basalt::core::kMlockRange;
    return basalt::core::start_exit_code(basalt::program::generate::run(argc, argv));
}
