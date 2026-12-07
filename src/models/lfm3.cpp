#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

uint64_t voltron_splitmix64(uint64_t v) {
    v += 0x9E3779B97F4A7C15ULL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

bool voltron_is_prime(int64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

int64_t voltron_nth_prime_after(int64_t start, int n) {
    int64_t p = start;
    for (int i = 0; i < n; ++i) {
        ++p;
        while (!voltron_is_prime(p)) {
            ++p;
        }
    }
    return p;
}

struct voltron_ngram_meta {
    static constexpr int NGRAM_SIZE      = 4;
    static constexpr int HEADS_PER_NGRAM = 8;
    static constexpr int N_HEADS         = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM; // 24

    uint64_t mults[NGRAM_SIZE];
    int64_t  head_vocab_sizes[N_HEADS];
    int64_t  head_offsets[N_HEADS];
    int64_t  total_rows = 0;

    void init(int64_t vocab_size, int64_t base_bucket, int layer_index, int seed) {
        const uint64_t max_long = (1ULL << 63) - 1;
        const uint64_t mult_max = max_long / std::max<uint64_t>((uint64_t)vocab_size, 1ULL);
        const uint64_t half     = std::max<uint64_t>(1ULL, mult_max / 2);
        const uint64_t base     = (uint64_t)seed + 0x9E3779B1ULL * (uint64_t)layer_index;
        for (int i = 0; i < NGRAM_SIZE; ++i) {
            const uint64_t h = voltron_splitmix64(base + 0x9E3779B97F4A7C15ULL * (uint64_t)(i + 1));
            mults[i] = 2 * (h % half) + 1;
        }
        int64_t total = 0;
        for (int h = 0; h < N_HEADS; ++h) {
            const int64_t p = voltron_nth_prime_after(base_bucket - 1, layer_index * N_HEADS + h + 1);
            head_vocab_sizes[h] = p;
            head_offsets[h]     = total;
            total += p;
        }
        total_rows = ((total + 127) / 128) * 128;
    }
};

class llm_graph_input_voltron_ngram : public llm_graph_input_i {
public:
    struct layer_entry {
        int                il;
        voltron_ngram_meta meta;
        ggml_tensor *      t_ids = nullptr; // [24, n_tokens] I32
    };

    const llama_kv_cache_context * mctx       = nullptr;
    std::vector<layer_entry>       layers;
    ggml_tensor *                  t_pad_mask = nullptr; // [1, n_tokens] F32
    int32_t                        eos_id     = LLAMA_TOKEN_NULL;
    int32_t                        pad_id     = LLAMA_TOKEN_NULL;
    int64_t                        n_vocab    = 0;

    // scratch buffers reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<float>       pad_mask;
    std::vector<int32_t>     ids_buf;

    bool can_reuse(const llm_graph_params & params) override {
        if (params.mctx) {
            mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx)->get_attn()->get_base();
        } else {
            mctx = nullptr;
        }
        return t_pad_mask->ne[1] == params.ubatch.n_tokens;
    }

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n_tokens = ubatch->n_tokens;
        if (n_tokens == 0) {
            return;
        }

        const int32_t safe_eos = (eos_id >= 0 && eos_id < n_vocab) ? eos_id : 0;
        auto tok_of = [&](int64_t t) -> int32_t {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[t]);
            if (is_embd) {
                return safe_eos;
            }
            const int32_t tok = ubatch->token[t];
            return (tok >= 0 && tok < n_vocab) ? tok : safe_eos;
        };

        pad_mask.assign(n_tokens, 1.0f);

        constexpr int n_prev = voltron_ngram_meta::NGRAM_SIZE - 1; // 3
        if (mctx) {
            mctx->get_prev_tokens(*ubatch, n_prev, prev);
        }

        std::vector<std::array<int32_t, voltron_ngram_meta::NGRAM_SIZE>> shifted(n_tokens);
        for (int64_t t = 0; t < n_tokens; ++t) {
            const int32_t tok    = tok_of(t);
            const bool    is_pad = (pad_id != LLAMA_TOKEN_NULL && tok == pad_id);

            shifted[t][0] = tok;
            bool bnd = false;
            for (int s = 1; s < voltron_ngram_meta::NGRAM_SIZE; ++s) {
                int32_t ptok = safe_eos;
                if (mctx) {
                    const llama_token cached = prev[t * n_prev + (n_prev - s)];
                    if (cached >= 0 && cached < n_vocab) {
                        ptok = cached;
                    }
                } else if (t >= s) {
                    ptok = tok_of(t - s);
                }

                if (bnd || ptok == safe_eos || (pad_id != LLAMA_TOKEN_NULL && ptok == pad_id)) {
                    bnd = true;
                    shifted[t][s] = safe_eos;
                } else {
                    shifted[t][s] = ptok;
                }
            }

            if (is_pad) {
                pad_mask[t] = 0.0f;
            }
        }

        ggml_backend_tensor_set(t_pad_mask, pad_mask.data(), 0, n_tokens * sizeof(float));

        ids_buf.resize(n_tokens * voltron_ngram_meta::N_HEADS);
        for (const auto & le : layers) {
            const auto & meta = le.meta;
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int order = 2; order <= voltron_ngram_meta::NGRAM_SIZE; ++order) {
                    uint64_t mixed = (uint64_t)shifted[t][0] * meta.mults[0];
                    for (int p = 1; p < order; ++p) {
                        mixed ^= (uint64_t)shifted[t][p] * meta.mults[p];
                    }
                    const int64_t signed_mixed = (int64_t)mixed;
                    const int lo = (order - 2) * voltron_ngram_meta::HEADS_PER_NGRAM;
                    const int hi = (order - 1) * voltron_ngram_meta::HEADS_PER_NGRAM;
                    for (int h = lo; h < hi; ++h) {
                        const int64_t vs = meta.head_vocab_sizes[h];
                        int64_t r = signed_mixed % vs;
                        if (r < 0) r += vs;
                        ids_buf[t * voltron_ngram_meta::N_HEADS + h] = (int32_t)(r + meta.head_offsets[h]);
                    }
                }
            }
            ggml_backend_tensor_set(le.t_ids, ids_buf.data(), 0, ids_buf.size() * sizeof(int32_t));
        }
    }
};

} // namespace

void llama_model_lfm3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.is_recr_impl[il] = hparams.n_head_kv(il) == 0;
    }

    // LFM3 always mixes full and sliding window attention layers
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
    if (!hparams.is_swa_any()) {
        throw std::runtime_error("LFM3 requires sliding window attention layers");
    }
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);

    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa);

    // d1: full attention layers read the prompt both ways, sliding window layers stay causal
    if (!hparams.causal_attn) {
        hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;
    }

    switch (hparams.n_ff()) {
        case 7680: type = LLM_TYPE_1_7B; break;
        default:   type = LLM_TYPE_UNKNOWN;
    }

    // Optional Voltron conditional N-gram memory metadata
    std::vector<int32_t> ngram_layers;
    if (ml.get_arr(LLM_KV_NGRAM_INJECT_LAYERS, ngram_layers, false)) {
        std::vector<int32_t> embed_dims, base_buckets, layer_indices, seeds;
        ml.get_arr(LLM_KV_NGRAM_EMBED_DIMS,    embed_dims);
        ml.get_arr(LLM_KV_NGRAM_BASE_BUCKETS,  base_buckets);
        ml.get_arr(LLM_KV_NGRAM_LAYER_INDICES, layer_indices);
        ml.get_arr(LLM_KV_NGRAM_SEEDS,         seeds);
        if (embed_dims.size() != ngram_layers.size() || base_buckets.size() != ngram_layers.size() ||
            layer_indices.size() != ngram_layers.size() || seeds.size() != ngram_layers.size()) {
            throw std::runtime_error("LFM3 N-gram metadata arrays must have equal length");
        }
        if (hparams.n_shortconv_l_cache <= 1) {
            throw std::runtime_error("LFM3 N-gram requires shortconv.l_cache > 1");
        }
        for (size_t k = 0; k < ngram_layers.size(); ++k) {
            const int32_t il = ngram_layers[k];
            if (il < 0 || il >= (int32_t)hparams.n_layer()) {
                throw std::runtime_error("LFM3 N-gram inject_layer out of range");
            }
            if (hparams.has_ngram(il)) {
                throw std::runtime_error("LFM3 N-gram duplicate inject_layer");
            }
            if (hparams.is_recr(il)) {
                throw std::runtime_error("LFM3 N-gram cannot be placed on a recurrent shortconv layer");
            }
            if (embed_dims[k] <= 0 || embed_dims[k] % voltron_ngram_meta::N_HEADS != 0) {
                throw std::runtime_error("LFM3 N-gram embed_dim must be a positive multiple of 24");
            }
            if (base_buckets[k] <= 1 || base_buckets[k] > (1 << 24)) {
                throw std::runtime_error("LFM3 N-gram base_bucket out of range");
            }
            if (layer_indices[k] < 0) {
                throw std::runtime_error("LFM3 N-gram layer_index must be non-negative");
            }
            hparams.ngram_embed_dim[il]   = embed_dims[k];
            hparams.ngram_base_bucket[il] = base_buckets[k];
            hparams.ngram_layer_index[il] = layer_indices[k];
            hparams.ngram_seed[il]        = seeds[k];
        }
    }
}

void llama_model_lfm3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    int rope_freqs_flag = 0;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_FFN_NORM,       "weight", i), {n_embd}, 0);
        // absent when use_sandwich_norm is false
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,  "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        if ((layer.attn_post_norm == nullptr) != (layer.ffn_post_norm == nullptr)) {
            throw std::runtime_error("LFM3 requires both post norms or neither");
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);

        if (!hparams.is_recr(i)) {
            // note: n_embd_head_k * n_head may differ from n_embd
            const int64_t n_embd_q = n_embd_head_k * n_head;
            const int64_t n_embd_k = hparams.n_embd_k_gqa(i);
            const int64_t n_embd_v = hparams.n_embd_v_gqa(i);
            if (n_embd_k != n_embd_v) {
                throw std::runtime_error("LFM3 requires equal key and value sizes");
            }

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

            create_tensor_qkv(layer, i, n_embd, n_embd_q, n_embd_k, n_embd_v, 0);

            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_q, n_embd}, 0);

            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_head}, 0);

            if (!hparams.is_swa(i)) {
                layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_embd_head_k / 2}, rope_freqs_flag);
                rope_freqs_flag = TENSOR_DUPLICATED;
            }
        } else {
            layer.shortconv.conv     = create_tensor(tn(LLM_TENSOR_SHORTCONV_CONV,    "weight", i), {hparams.n_shortconv_l_cache, n_embd}, 0);
            layer.shortconv.in_proj  = create_tensor(tn(LLM_TENSOR_SHORTCONV_INPROJ,  "weight", i), {n_embd, 3 * n_embd}, 0);
            layer.shortconv.out_proj = create_tensor(tn(LLM_TENSOR_SHORTCONV_OUTPROJ, "weight", i), {n_embd, n_embd}, 0);
        }

        if (hparams.has_ngram(i)) {
            const int64_t embed_dim = hparams.ngram_embed_dim[i];
            const int64_t head_dim  = embed_dim / voltron_ngram_meta::N_HEADS;
            voltron_ngram_meta meta;
            meta.init(n_vocab, hparams.ngram_base_bucket[i], hparams.ngram_layer_index[i], hparams.ngram_seed[i]);

            layer.ngram.table         = create_tensor(tn(LLM_TENSOR_NGRAM_TABLE,       "weight", i), {head_dim, meta.total_rows}, TENSOR_READ_LAZY | TENSOR_NOT_REQUIRED);
            layer.ngram.key_proj      = create_tensor(tn(LLM_TENSOR_NGRAM_KEY_PROJ,    "weight", i), {embed_dim, n_embd}, 0);
            layer.ngram.value_proj    = create_tensor(tn(LLM_TENSOR_NGRAM_VALUE_PROJ,  "weight", i), {embed_dim, n_embd}, 0);
            layer.ngram.norm_key      = create_tensor(tn(LLM_TENSOR_NGRAM_NORM_KEY,    "weight", i), {n_embd}, 0);
            layer.ngram.norm_query    = create_tensor(tn(LLM_TENSOR_NGRAM_NORM_QUERY,  "weight", i), {n_embd}, 0);
            layer.ngram.conv          = create_tensor(tn(LLM_TENSOR_NGRAM_CONV,        "weight", i), {hparams.n_shortconv_l_cache, n_embd}, 0);
            layer.ngram.domain_norm   = create_tensor(tn(LLM_TENSOR_NGRAM_DOMAIN_NORM, "weight", i), {n_embd}, 0);
            layer.ngram.domain_gate   = create_tensor(tn(LLM_TENSOR_NGRAM_DOMAIN_GATE, "weight", i), {n_embd, 1}, 0);
            layer.ngram.domain_gate_b = create_tensor(tn(LLM_TENSOR_NGRAM_DOMAIN_GATE, "bias",   i), {1}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_lfm3::build_arch_graph(const llm_graph_params & params) const {
    if (!hparams.causal_attn) {
        return std::make_unique<graph<true>>(params);
    }
    return std::make_unique<graph<false>>(params);
}

template <bool decision>
llama_model_lfm3::graph<decision>::graph(const llm_graph_params & params) :
    llm_build_lfm_base(params) {
    auto build_attn_block = [this](ggml_tensor * cur_in,
                                   ggml_tensor * inp_pos,
                                   auto *        inp_attn,
                                   int           il) -> ggml_tensor * {
        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        const int64_t n_head_il   = hparams.n_head(il);
        const int64_t n_head_kv   = hparams.n_head_kv(il);

        auto [q, k, v] = build_qkv(model.layers[il], cur_in, n_embd_head, n_head_il, n_head_kv, il);

        q = build_norm(q, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
        cb(q, "model.layers.{}.self_attn.q_layernorm", il);
        k = build_norm(k, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
        cb(k, "model.layers.{}.self_attn.k_layernorm", il);

        q = build_rope(q, inp_pos, il);
        k = build_rope(k, inp_pos, il);

        ggml_tensor * attn_out = build_attn(inp_attn,
                NULL, NULL,
                q, k, v, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
        cb(attn_out, "attn_out", il);

        ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, cur_in);
        gate = ggml_sigmoid(ctx0, gate);
        cb(gate, "model.layers.{}.self_attn.gate", il);

        ggml_tensor * attn_3d = ggml_reshape_3d(ctx0, attn_out, n_embd_head, n_head_il, n_tokens);
        ggml_tensor * gate_3d = ggml_reshape_3d(ctx0, gate,     1,           n_head_il, n_tokens);
        attn_3d = ggml_mul(ctx0, attn_3d, gate_3d);
        attn_out = ggml_reshape_2d(ctx0, attn_3d, n_embd_head * n_head_il, n_tokens);

        ggml_tensor * out = build_lora_mm(model.layers[il].wo, attn_out);
        cb(out, "model.layers.{}.self_attn.out_proj", il);

        return out;
    };

    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    cb(cur, "model.embed_tokens", -1);

    ggml_build_forward_expand(gf, cur);

    // decision: no memory, the whole prompt is read in one batch
    auto * inp_hybrid = decision ? nullptr : build_inp_mem_hybrid_iswa();
    auto * inp_attn   = decision ? build_attn_inp_no_cache() : nullptr;

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Optional Voltron conditional N-gram inputs
    std::unique_ptr<llm_graph_input_voltron_ngram> inp_ngram;
    std::vector<ggml_tensor *> ngram_ids(n_layer, nullptr);
    for (int il = 0; il < n_layer; ++il) {
        if (hparams.has_ngram(il) && model.layers[il].ngram.table != nullptr) {
            if (!inp_ngram) {
                inp_ngram = std::make_unique<llm_graph_input_voltron_ngram>();
                inp_ngram->mctx       = (!decision && mctx)
                    ? static_cast<const llama_memory_hybrid_iswa_context *>(mctx)->get_attn()->get_base()
                    : nullptr;
                inp_ngram->eos_id     = model.vocab.token_eos();
                inp_ngram->pad_id     = model.vocab.token_pad();
                inp_ngram->n_vocab    = model.vocab.n_tokens();
                inp_ngram->t_pad_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
                ggml_set_input(inp_ngram->t_pad_mask);
            }
            llm_graph_input_voltron_ngram::layer_entry le;
            le.il = il;
            le.meta.init(model.vocab.n_tokens(), hparams.ngram_base_bucket[il], hparams.ngram_layer_index[il], hparams.ngram_seed[il]);
            le.t_ids = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, voltron_ngram_meta::N_HEADS, n_tokens);
            ggml_set_input(le.t_ids);
            ngram_ids[il] = le.t_ids;
            inp_ngram->layers.push_back(le);
        }
    }
    ggml_tensor * inp_ngram_pad_mask = inp_ngram ? inp_ngram->t_pad_mask : nullptr;
    if (inp_ngram) {
        res->add_input(std::move(inp_ngram));
    }

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = cur;

        auto * prev_cur = cur;

        cur = build_norm(cur, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "model.layers.{}.operator_norm", il);

        if (hparams.is_recr(il)) {
            if constexpr (decision) {
                cur = build_lfm_shortconv(cur, il);
            } else {
                const auto * mctx_recr = static_cast<const llama_memory_hybrid_iswa_context *>(mctx)->get_recr();
                cur = build_lfm_shortconv(mctx_recr, inp_hybrid->get_recr(), cur, il);
            }
        } else if constexpr (decision) {
            cur = build_attn_block(cur, inp_pos, inp_attn, il);
        } else {
            cur = build_attn_block(cur, inp_pos, inp_hybrid->get_attn(), il);
        }

        if (model.layers[il].attn_post_norm) {
            cur = build_norm(cur, model.layers[il].attn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "model.layers.{}.post_operator_norm", il);
        }

        if (il == n_layer - 1 && inp_out_ids && !(hparams.has_ngram(il) && model.layers[il].ngram.table != nullptr)) {
            cur      = ggml_get_rows(ctx0, cur, inp_out_ids);
            prev_cur = ggml_get_rows(ctx0, prev_cur, inp_out_ids);
        }

        cur = ggml_add(ctx0, cur, prev_cur);

        auto * ffn_norm_out = build_norm(cur, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(ffn_norm_out, "model.layers.{}.ffn_norm", il);

        ggml_tensor * ffn_out = build_lfm_dense_ffn(ffn_norm_out, il);

        if (model.layers[il].ffn_post_norm) {
            ffn_out = build_norm(ffn_out, model.layers[il].ffn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(ffn_out, "model.layers.{}.post_ffn_norm", il);
        }

        cur = ggml_add(ctx0, ffn_out, cur);

        if (hparams.has_ngram(il) && model.layers[il].ngram.table != nullptr) {
            const auto & ng = model.layers[il].ngram;
            const int64_t embed_dim = hparams.ngram_embed_dim[il];

            ggml_tensor * ids_flat = ggml_reshape_1d(ctx0, ngram_ids[il], voltron_ngram_meta::N_HEADS * n_tokens);
            ggml_tensor * emb      = ggml_get_rows(ctx0, ng.table, ids_flat);
            emb = ggml_reshape_2d(ctx0, emb, embed_dim, n_tokens);

            ggml_tensor * k = build_lora_mm(ng.key_proj, emb);
            k = build_norm(k, ng.norm_key, NULL, LLM_NORM_RMS, il);

            ggml_tensor * v = build_lora_mm(ng.value_proj, emb);

            ggml_tensor * q = build_norm(cur, ng.norm_query, NULL, LLM_NORM_RMS, il);

            ggml_tensor * raw_gate = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, q));
            raw_gate = ggml_scale(ctx0, raw_gate, 1.0f / sqrtf((float)n_embd));
            ggml_tensor * abs_gate = ggml_clamp(ctx0, ggml_abs(ctx0, raw_gate), 1e-6f, 1e30f);
            raw_gate = ggml_mul(ctx0, ggml_sqrt(ctx0, abs_gate), ggml_sgn(ctx0, raw_gate));
            ggml_tensor * alpha_ctx = ggml_sigmoid(ctx0, raw_gate);

            ggml_tensor * dom_h     = build_norm(cur, ng.domain_norm, NULL, LLM_NORM_RMS, il);
            ggml_tensor * dom_logit = ggml_add(ctx0, build_lora_mm(ng.domain_gate, dom_h), ng.domain_gate_b);
            ggml_tensor * alpha_dom = ggml_sigmoid(ctx0, dom_logit);

            ggml_tensor * alpha = ggml_mul(ctx0, ggml_mul(ctx0, alpha_dom, alpha_ctx), inp_ngram_pad_mask);
            ggml_tensor * gated = ggml_mul(ctx0, v, alpha);

            const uint32_t d_conv = hparams.n_shortconv_l_cache - 1;
            if constexpr (decision) {
                ggml_tensor * gx = ggml_cont(ctx0, ggml_transpose(ctx0, gated));
                gx = ggml_pad_ext(ctx0, gx, d_conv, 0, 0, 0, 0, 0, 0, 0);
                ggml_tensor * conv_out = ggml_ssm_conv(ctx0, gx, ng.conv);
                cur = ggml_add(ctx0, cur, ggml_silu(ctx0, conv_out));
            } else {
                const int64_t n_seq_tokens = ubatch.n_seq_tokens;
                const int64_t n_seqs       = ubatch.n_seqs;
                const auto *  mctx_recr    = static_cast<const llama_memory_hybrid_iswa_context *>(mctx)->get_recr();
                auto *        inp_recr     = inp_hybrid->get_recr();

                ggml_tensor * gx = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, gated, n_embd, n_seq_tokens, n_seqs));

                auto * conv_state = mctx_recr->get_r_l(il);
                auto * conv_rs    = build_rs(inp_recr, conv_state, hparams.n_embd_r(), n_seqs);
                auto * conv       = ggml_reshape_3d(ctx0, conv_rs, d_conv, n_embd, n_seqs);

                gx = ggml_concat(ctx0, conv, gx, 0);
                build_conv_state_store(inp_recr, conv_state, gx, d_conv, 0);

                ggml_tensor * conv_out = ggml_ssm_conv(ctx0, gx, ng.conv);
                conv_out = ggml_reshape_2d(ctx0, conv_out, n_embd, n_tokens);
                cur = ggml_add(ctx0, cur, ggml_silu(ctx0, conv_out));
            }

            if (il == n_layer - 1 && inp_out_ids) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            }
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}

template struct llama_model_lfm3::graph<false>;
template struct llama_model_lfm3::graph<true>;
