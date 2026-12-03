// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    constexpr uint64_t GiB = 1ull << 30;
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        CHECK(may_resume(kStop, kStop, whole) && may_resume(whole, kStop, whole));
        CHECK(!may_resume(whole - 1, kStop, whole) && !may_resume(cut, kStop, whole) && !may_resume(1, kStop, whole));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(may_resume(cut, cut, whole) && may_resume(0, kStop, whole));
    }
    {
        constexpr int cap = 15360;
        const auto shape = [&](int n, int prefix) {
            std::vector<int> chunks;
            for (int off = 0; off < n;) {
                const int t = next_chunk_size(n - off, cap, prefix - off);
                CHECK(t > 0 && t <= cap);
                if (t <= 0 || t > cap) break;
                chunks.push_back(t);
                off += t;
            }
            return chunks;
        };
        CHECK((shape(32767, 30099) == std::vector<int>{cap, 14592, 2815}));
        const auto long_read = shape(199999, 197331);
        CHECK(long_read.size() == 14 && std::count(long_read.begin(), long_read.end(), cap) == 12);
        CHECK(long_read.size() == 14 && long_read[12] == 12800 && long_read[13] == 2879);
        CHECK((shape(32767, 0) == std::vector<int>{cap, cap, 2047}));       // all rows run in full
        CHECK((shape(32767, 50000) == std::vector<int>{cap, cap, 2047}));   // partial request wholly before its cut
        CHECK((shape(32767, cap) == std::vector<int>{cap, cap, 2047}));     // full-depth suffix needs two chunks
        CHECK(next_chunk_size(cap + 301, cap, 301) == 301);                 // at the exact fit, rounding would overflow
        CHECK(next_chunk_size(cap + 301, cap, cap) == cap);                 // cut already at the boundary
        CHECK(next_chunk_size(0, cap, 500) == 0);                           // terminal Engram lookahead
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    // Up to four picks fit in the residual lanes. Each further pick adds an embedding row
    // and every pick needs its two routing indices.
    {
        Dims m = d;
        m.n_used = 3;
        const uint64_t p3 = per_token_bytes(m);
        m.n_used = 4;
        CHECK(per_token_bytes(m) == p3 + 2 * sizeof(int32_t));
        m.n_used = 5;
        CHECK(per_token_bytes(m) == p3 + 4 * sizeof(int32_t) + d.n_embd * sizeof(float));
    }
    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    {
        Dims m = d;
        m.attn_scratch_bytes = m.attn_fixed_bytes = 416ull << 20;
        CHECK(shared_attn_bytes(m, 1024) == (40ull << 20));
        CHECK(shared_attn_bytes(m, 16384) == m.attn_scratch_bytes);
        CHECK(workspace_bytes(m, 1024) == workspace_bytes(d, 1024) + (376ull << 20));
        CHECK(workspace_bytes(m, 16384) == workspace_bytes(d, 16384));
        m.n_used = 4;
        CHECK(shared_attn_bytes(m, 16384) == 0);
    }
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) == per_token_bytes(d) * 4096);
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kHomeChunk + 1024);
    CHECK(plan_chunk(d, chunk_bytes(d, 12288, kLong) + kMargin, kMargin, kLong).chunk == 12288);
    {
        const uint64_t w8 = chunk_bytes(d, 8192, kLong) + kMargin;
        const uint64_t w12 = chunk_bytes(d, 12288, kLong) + kMargin;
        const uint64_t w16 = chunk_bytes(d, 16384, kLong) + kMargin;
        CHECK(lending_reduces_passes(d, w8, kMargin, w16 - w8, 32768, 32768));   // four passes become two
        CHECK(!lending_reduces_passes(d, w8, kMargin, 1, 32768, 32768));           // unchanged cap
        CHECK(!lending_reduces_passes(d, w16, kMargin, w16, 200000, 200000));      // maximum chunk already fits
        CHECK(!lending_reduces_passes(d, w12, kMargin, w16 - w12, 21000, 21000));  // larger cap, still two passes
        CHECK(!lending_reduces_passes(d, w8, kMargin, w16 - w8, 4800, 4800));      // unread suffix fits
        CHECK(!lending_reduces_passes(d, w8, kMargin, w16 - w8, 16384, 8192));     // a checkpoint forces two reads
        CHECK(!lending_reduces_passes(d, w8, kMargin, w16 - w8, 24576, 8192));     // future text could be two more 8K segments
        CHECK(lending_reduces_passes(d, w8, kMargin, w16 - w8, 24576, 16384));     // this part saves one pass
        CHECK(lending_reduces_passes(d, 0, kMargin, w8, 8192, 8192));              // only the lent workspace fits
        CHECK(!lending_reduces_passes(d, 0, kMargin, 1, 8192, 8192));               // neither fits
    }
    CHECK(plan_chunk(d, chunk_bytes(d, 12288, kLong) + kMargin - 1, kMargin, kLong).chunk == 11264);
    // the two ordinary stages can run a long chunk with room for its token-index array
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + 16384ull * d.n_used * sizeof(int32_t));
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + pairs_chunk * d.n_used * sizeof(int32_t));
    CHECK(plan_chunk(d, chunk_bytes(d, 16384, kLong) + kMargin, kMargin, kLong).chunk == 16384);
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096);
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
