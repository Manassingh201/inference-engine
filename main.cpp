#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <random>


//model config

struct Config {
    int dim;

    int hidden_dim;

    int n_layers; // stacking of transforms blocks

    int n_heads;  // heads of attention blocks

    int n_kv_heads;  // for GQA

    int vocab_size;

    int seq_len;
};

//model weights 


struct TransformerWeigths {

    std::vector<float> token_embedding_table;  // [vocab_size *  dim]

    std::vector<float> rms_att_weight; // norm before att [n_layers * dim]
    std::vector<float> rms_fnn_weight; // before ffn    " [nlayers * dim ]"
    /*
        wq [n_layers * dim * dim]
        wk [n_layers * kv_dim * dim]
        wv [n_layers * kv_dim * dim]
    */
    std::vector<float> wq, wk, wv, wo; 

    // ffn 
     // w1: gate projection,   [n_layers, hidden_dim, dim]
    // w2: output projection, [n_layers, dim, hidden_dim]
    // w3: up projection,     [n_layers, hidden_dim, dim]
    std::vector<float> w1, w2, w3;

    std::vector<float> rms_final_weight;


    std::vector<float> wcls; //[vocab * dim]

};

struct RunState {
    std::vector<float> x;        // current hidden state [dim]
    std::vector<float> xb;       // temp buffer [dim]
    std::vector<float> xb2;      // second temp buffer [dim]
    std::vector<float> hb;       // FFN hidden buffer [hidden_dim]
    std::vector<float> hb2;      // FFN hidden second branch [hidden_dim]
    std::vector<float> q;        // query vector [dim]
    std::vector<float> k;        // key vector [dim]
    std::vector<float> v;        // value vector [dim]
    std::vector<float> att;      // attention scores [seq_len]
    std::vector<float> logits;   // output logits [vocab_size]

    // KV cache:
    // For each layer, for each time step, store K and V vectors.
    // Shapes:
    // key_cache   [n_layers, seq_len, dim]
    // value_cache [n_layers, seq_len, dim]
    std::vector<float> key_cache;
    std::vector<float> value_cache;
};

static void read_floats(std::ifstream& in, std::vector<float>& dst, size_t count) {
    dst.resize(count);
    in.read(reinterpret_cast<char*>(dst.data()), count * sizeof(float));
    if (!in) {
        throw std::runtime_error("Failed to read float block from model file.");
    }
}

bool load_model(const std::string &path, Config &cfg, TransformerWeigths& w){
    std::ifstream in(path, std::ios::binary);
    if(!in){
        std::cerr<<"Failed to open the model" << path << std::endl;
        return false;
    } 

    in.read(reinterpret_cast<char*>(&cfg), sizeof(Config));
    if(!in){
        std::cerr << "failed to read model header config header. \n";
        return false;
    }
    bool shared_weights = cfg.vocab_size > 0;
    cfg.vocab_size = std::abs(cfg.vocab_size);

    std::cout << "Loaded config:\n";
    std::cout << "  dim        = " << cfg.dim << "\n";
    std::cout << "  hidden_dim = " << cfg.hidden_dim << "\n";
    std::cout << "  n_layers   = " << cfg.n_layers << "\n";
    std::cout << "  n_heads    = " << cfg.n_heads << "\n";
    std::cout << "  n_kv_heads = " << cfg.n_kv_heads << "\n";
    std::cout << "  vocab_size = " << cfg.vocab_size << "\n";
    std::cout << "  seq_len    = " << cfg.seq_len << "\n";
    std::cout << "  shared_weights = " << shared_weights << "\n";

    int kv_dim = (cfg.dim / cfg.n_heads) * cfg.n_kv_heads;
    read_floats(in, w.token_embedding_table, (size_t)cfg.vocab_size * cfg.dim);
    read_floats(in, w.rms_att_weight, (size_t)cfg.n_layers * cfg.dim);

    read_floats(in, w.wq, (size_t)cfg.n_layers * cfg.dim * cfg.dim);
    read_floats(in, w.wk, (size_t)cfg.n_layers * kv_dim * cfg.dim);
    read_floats(in, w.wv, (size_t)cfg.n_layers * kv_dim * cfg.dim);
    read_floats(in, w.wo, (size_t)cfg.n_layers * cfg.dim * cfg.dim);

    read_floats(in, w.rms_fnn_weight, (size_t)cfg.n_layers * cfg.dim);

    read_floats(in, w.w1, (size_t)cfg.n_layers * cfg.hidden_dim * cfg.dim);
    read_floats(in, w.w2, (size_t)cfg.n_layers * cfg.dim * cfg.hidden_dim);
    read_floats(in, w.w3, (size_t)cfg.n_layers * cfg.hidden_dim * cfg.dim);

    read_floats(in, w.rms_final_weight, cfg.dim);

    in.seekg((size_t)cfg.seq_len * (cfg.dim / cfg.n_heads) * sizeof(float), std::ios::cur);

    if (shared_weights) {
        w.wcls = w.token_embedding_table;
    } else {
        read_floats(in, w.wcls, (size_t)cfg.vocab_size * cfg.dim);
    }

    std::cout << "Model weights loaded successfully.\n";
    return true;

}   

// ============================================================
// 6) RUNTIME STATE ALLOCATION
// ============================================================
// Allocate all working buffers once.
void allocate_run_state(const Config& cfg, RunState& s) {
    int kv_dim = (cfg.dim / cfg.n_heads) * cfg.n_kv_heads;

    s.x.resize(cfg.dim);
    s.xb.resize(cfg.dim);
    s.xb2.resize(cfg.dim);
    s.hb.resize(cfg.hidden_dim);
    s.hb2.resize(cfg.hidden_dim);
    s.q.resize(cfg.dim);
    s.k.resize(kv_dim); 
    s.v.resize(kv_dim);
    s.att.resize(cfg.n_heads * cfg.seq_len); 
    s.logits.resize(cfg.vocab_size);

    s.key_cache.resize((size_t)cfg.n_layers * cfg.seq_len * kv_dim);   
    s.value_cache.resize((size_t)cfg.n_layers * cfg.seq_len * kv_dim); 
}


struct Tokenizer {
    std::vector<std::string> vocab;       // token strings
    std::vector<float> vocab_scores; // BPE merge scores
    int vocab_size;
    int max_token_length;
    unsigned char byte_pieces[512];       // single-byte fallback tokens
};

bool load_tokenizer(const std::string& path, Tokenizer& t, int vocab_size) {
    t.vocab_size = vocab_size;
    t.vocab.resize(vocab_size);
    t.vocab_scores.resize(vocab_size);

    // byte_pieces: printable fallback for raw byte tokens
    for (int i = 0; i < 256; i++) {
        t.byte_pieces[i * 2]     = (unsigned char)i;
        t.byte_pieces[i * 2 + 1] = '\0';
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open tokenizer: " << path << "\n";
        return false;
    }

    in.read(reinterpret_cast<char*>(&t.max_token_length), sizeof(int));

    for (int i = 0; i < vocab_size; i++) {
        in.read(reinterpret_cast<char*>(&t.vocab_scores[i]), sizeof(float));
        int len = 0;
        in.read(reinterpret_cast<char*>(&len), sizeof(int));
        t.vocab[i].resize(len);
        in.read(&t.vocab[i][0], len);
    }

    std::cout << "Tokenizer loaded. vocab_size=" << vocab_size
              << " max_token_length=" << t.max_token_length << "\n";
    return true;
}

// decode a single token id string
const char* decode(const Tokenizer& t, int prev_token, int token) {
    const char* piece = t.vocab[token].c_str();
    // BOS token: skip leading space
    if (prev_token == 1 && piece[0] == ' ') piece++;
    // raw byte token fallback: <0x41> style
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        return reinterpret_cast<const char*>(t.byte_pieces + byte_val * 2);
    }
    return piece;
}

// encode a string -> token ids (BPE)
void encode(const Tokenizer& t, const std::string& text,
            bool bos, bool eos, std::vector<int>& out_tokens) {
    out_tokens.clear();
    if (bos) out_tokens.push_back(1); // BOS token id = 1

    // encode each character as a fallback first
    for (unsigned char c : text) {
        // find the vocab entry matching this single char
        std::string ch_str(1, (char)c);
        // search vocab for exact match
        int id = -1;
        for (int i = 0; i < t.vocab_size; i++) {
            if (t.vocab[i] == ch_str) { id = i; break; }
        }
        if (id == -1) {
            // use byte fallback
            char buf[8];
            snprintf(buf, sizeof(buf), "<0x%02X>", c);
            for (int i = 0; i < t.vocab_size; i++) {
                if (t.vocab[i] == buf) { id = i; break; }
            }
        }
        if (id != -1) out_tokens.push_back(id);
    }

    // BPE merges: repeatedly merge the best adjacent pair
    while (true) {
        float best_score = -1e10f;
        int   best_id    = -1;
        int   best_idx   = -1;

        for (int i = 0; i + 1 < (int)out_tokens.size(); i++) {
            std::string merged = t.vocab[out_tokens[i]] + t.vocab[out_tokens[i+1]];
            // look up merged token
            for (int j = 0; j < t.vocab_size; j++) {
                if (t.vocab[j] == merged && t.vocab_scores[j] > best_score) {
                    best_score = t.vocab_scores[j];
                    best_id    = j;
                    best_idx   = i;
                }
            }
        }
        if (best_idx == -1) break; // no more merges

        // replace pair at best_idx with merged token
        out_tokens[best_idx] = best_id;
        out_tokens.erase(out_tokens.begin() + best_idx + 1);
    }

    if (eos) out_tokens.push_back(2); // EOS token id = 2
}

void rmsnorm(float* out, const float* x, const float* weight, int size) {
    float ss = 0.0f;
    for (int i = 0; i < size; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / size + 1e-5f);
    for (int i = 0; i < size; i++) out[i] = x[i] * ss * weight[i];
}

void softmax(float* x, int size) {
    float max_val = *std::max_element(x, x + size);
    float sum = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

void matmul(float* out, const float* x, const float* W, int cols, int rows) {
    for (int i = 0; i < rows; i++) {
        float val = 0.0f;
        for (int j = 0; j < cols; j++) val += W[i * cols + j] * x[j];
        out[i] = val;
    }
}

float* forward(const Config& cfg, const TransformerWeigths& w,
               RunState& s, int token, int pos) {

    int dim      = cfg.dim;
    int n_heads  = cfg.n_heads;
    int n_layers = cfg.n_layers;
    int head_size = dim / n_heads;
    int kv_dim   = (dim / n_heads) * cfg.n_kv_heads;
    int kv_mul   = n_heads / cfg.n_kv_heads; // for GQA

    // 1) TOKEN EMBEDDING: look up the embedding vector for this token
    const float* emb = w.token_embedding_table.data() + token * dim;
    std::copy(emb, emb + dim, s.x.begin());

    // 2) TRANSFORMER LAYERS
    for (int l = 0; l < n_layers; l++) {

        // --- ATTENTION BLOCK ---

        // RMSNorm before attention
        rmsnorm(s.xb.data(), s.x.data(),
                w.rms_att_weight.data() + l * dim, dim);

        // QKV projections
        // wq [n_layers, dim, dim]
        // wk [n_layers, kv_dim, dim]
        // wv [n_layers, kv_dim, dim]
        matmul(s.q.data(), s.xb.data(),
               w.wq.data() + l * dim * dim, dim, dim);
        matmul(s.k.data(), s.xb.data(),
               w.wk.data() + l * kv_dim * dim, dim, kv_dim);
        matmul(s.v.data(), s.xb.data(),
               w.wv.data() + l * kv_dim * dim, dim, kv_dim);

        // RoPE: rotate Q and K by position
        // Each head's pairs of values get rotated by angle based on position
        for (int h = 0; h < n_heads; h++) {
            float* qh = s.q.data() + h * head_size;
            for (int i = 0; i < head_size; i += 2) {
                float freq  = 1.0f / powf(10000.0f, (float)i / head_size);
                float val   = pos * freq;
                float fcr   = cosf(val), fci = sinf(val);
                float q0    = qh[i], q1 = qh[i+1];
                qh[i]   = q0 * fcr - q1 * fci;
                qh[i+1] = q0 * fci + q1 * fcr;
            }
        }
        for (int h = 0; h < cfg.n_kv_heads; h++) {
            float* kh = s.k.data() + h * head_size;
            for (int i = 0; i < head_size; i += 2) {
                float freq  = 1.0f / powf(10000.0f, (float)i / head_size);
                float val   = pos * freq;
                float fcr   = cosf(val), fci = sinf(val);
                float k0    = kh[i], k1 = kh[i+1];
                kh[i]   = k0 * fcr - k1 * fci;
                kh[i+1] = k0 * fci + k1 * fcr;
            }
        }

        // Store K, V into KV cache at this position
        // key_cache   [n_layers, seq_len, kv_dim]
        float* kc = s.key_cache.data()   + l * cfg.seq_len * kv_dim + pos * kv_dim;
        float* vc = s.value_cache.data() + l * cfg.seq_len * kv_dim + pos * kv_dim;
        std::copy(s.k.begin(), s.k.end(), kc);
        std::copy(s.v.begin(), s.v.end(), vc);

        // Multi-head attention
        // For each head, compute attention scores over all past positions
        for (int h = 0; h < n_heads; h++) {
            float* qh  = s.q.data() + h * head_size;
            float* ath = s.att.data() + h * cfg.seq_len;

            // score = Q · K / sqrt(head_size)
            for (int t = 0; t <= pos; t++) {
                int kv_head = h / kv_mul; // GQA: map query head to kv head
                float* kt = s.key_cache.data()
                            + l * cfg.seq_len * kv_dim
                            + t * kv_dim
                            + kv_head * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += qh[i] * kt[i];
                ath[t] = score / sqrtf((float)head_size);
            }

            // softmax over scores [0..pos]
            softmax(ath, pos + 1);

            // weighted sum of V vectors xb for this head
            float* out_h = s.xb.data() + h * head_size;
            std::fill(out_h, out_h + head_size, 0.0f);
            for (int t = 0; t <= pos; t++) {
                int kv_head = h / kv_mul;
                float* vt = s.value_cache.data()
                            + l * cfg.seq_len * kv_dim
                            + t * kv_dim
                            + kv_head * head_size;
                for (int i = 0; i < head_size; i++) out_h[i] += ath[t] * vt[i];
            }
        }

        // Output projection: xb2 = wo * xb
        matmul(s.xb2.data(), s.xb.data(),
               w.wo.data() + l * dim * dim, dim, dim);

        // Residual connection: x = x + xb2
        for (int i = 0; i < dim; i++) s.x[i] += s.xb2[i];

        // FFN BLOCK (SwiGLU)

        // RMSNorm before FFN
        rmsnorm(s.xb.data(), s.x.data(),
                w.rms_fnn_weight.data() + l * dim, dim);

        // gate = w1 * xb   (hidden_dim)
        // up   = w3 * xb   (hidden_dim)
        matmul(s.hb.data(),  s.xb.data(),
               w.w1.data() + l * cfg.hidden_dim * dim, dim, cfg.hidden_dim);
        matmul(s.hb2.data(), s.xb.data(),
               w.w3.data() + l * cfg.hidden_dim * dim, dim, cfg.hidden_dim);

        // SwiGLU activation: hb = silu(hb) * hb2
        // silu(x) = x * sigmoid(x)
        for (int i = 0; i < cfg.hidden_dim; i++) {
            float val = s.hb[i];
            val *= 1.0f / (1.0f + expf(-val)); // silu
            s.hb[i] = val * s.hb2[i];
        }

        // down projection: xb = w2 * hb
        matmul(s.xb.data(), s.hb.data(),
               w.w2.data() + l * dim * cfg.hidden_dim, cfg.hidden_dim, dim);

        // Residual connection
        for (int i = 0; i < dim; i++) s.x[i] += s.xb[i];
    }

    // 3) FINAL RMSNorm
    rmsnorm(s.x.data(), s.x.data(), w.rms_final_weight.data(), dim);

    // 4) CLASSIFIER: logits = wcls * x
    matmul(s.logits.data(), s.x.data(),
           w.wcls.data(), dim, cfg.vocab_size);

    return s.logits.data();
}


// int main() {
//     Config cfg{};
//     TransformerWeigths w;

//     if (!load_model("models/stories110M.bin", cfg, w))  return 1;

//     Tokenizer tok;
//     if (!load_tokenizer("models/tokenizer.bin", tok, cfg.vocab_size)) return 1;

//     // // quick test
//     // std::vector<int> tokens;
//     // encode(tok, "Once upon a time", true, false, tokens);
//     // std::cout << "Encoded tokens: ";
//     // for (int id : tokens) std::cout << id << " ";
//     // std::cout << "\n";

//         RunState s;
//     allocate_run_state(cfg, s);

//     // encode prompt
//     std::vector<int> tokens;
//     encode(tok, "", true, false, tokens);

//     // run forward pass for each prompt token
//     float* logits = nullptr;
//     for (int pos = 0; pos < (int)tokens.size(); pos++) {
//         logits = forward(cfg, w, s, tokens[pos], pos);
//     }

//     // print top predicted next token
//     int next = std::max_element(logits, logits + cfg.vocab_size) - logits;
//     std::cout << "Next token id: " << next << "\n";
//     std::cout << "Next token: " << decode(tok, tokens.back(), next) << "\n";


//     return 0;
// }

int main() {
    Config cfg{};
    TransformerWeigths w;
    if (!load_model("models/stories110M.bin", cfg, w)) return 1;

    Tokenizer tok;
    if (!load_tokenizer("models/tokenizer.bin", tok, cfg.vocab_size)) return 1;

    RunState s;
    allocate_run_state(cfg, s);

    // ---- settings ----
    std::string prompt = "once upon a time";
    int   steps          = 100;   // how many tokens to generate
    // ------------------

    // encode prompt
    std::vector<int> tokens;
    encode(tok, prompt, true, false, tokens);

    // print the prompt itself first
    std::cout << prompt;
   std::flush(std::cout);

    int prev_token = 1; // BOS
    int next       = -1;
    int pos        = 0;

    // phase 1: process prompt tokens (prefill)
    // we run forward on each prompt token but don't print them
    // (we already printed the prompt above)
    float* logits = nullptr;
    while (pos < (int)tokens.size()) {
        logits     = forward(cfg, w, s, tokens[pos], pos);
        prev_token = tokens[pos];
        pos++;
    }

    // phase 2: generation loop
    // greedily pick the highest logit token each time
    for (int step = 0; step < steps; step++) {

        // pick next token (greedy = argmax)
        next = (int)(std::max_element(logits, logits + cfg.vocab_size) - logits);

        // stop if EOS token (id=2)
        if (next == 2) break;

        // decode and print immediately (streaming feel)
        const char* piece = decode(tok, prev_token, next);
        std::cout << piece;
        std::flush(std::cout);

        // feed predicted token back in as next input
        logits     = forward(cfg, w, s, next, pos);
        prev_token = next;
        pos++;
    }

    std::cout << "\n";
    return 0;
}