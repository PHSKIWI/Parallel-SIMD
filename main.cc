#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <sys/time.h>
#include <omp.h>
#include "hnswlib/hnswlib/hnswlib.h"
#include "flat_scan.h"
// 可以自行添加需要的头文件
#include <arm_neon.h>
#include <queue>
#include <cstdint>
#include <cmath>
#include <functional>
#include <algorithm>
#include <limits>

using namespace hnswlib;

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d)
{
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n,4);
    fin.read((char*)&d,4);
    T* data = new T[n*d];
    int sz = sizeof(T);
    for(int i = 0; i < n; ++i){
        fin.read(((char*)data + i*d*sz), d*sz);
    }
    fin.close();

    std::cerr<<"load data "<<data_path<<"\n";
    std::cerr<<"dimension: "<<d<<"  number:"<<n<<"  size_per_element:"<<sizeof(T)<<"\n";

    return data;
}

struct SearchResult
{
    float recall;
    int64_t latency; // 单位us
};

void build_index(float* base, size_t base_number, size_t vecdim)
{
    const int efConstruction = 150; // 为防止索引构建时间过长，efc建议设置200以下
    const int M = 16; // M建议设置为16以下

    HierarchicalNSW<float> *appr_alg;
    InnerProductSpace ipspace(vecdim);
    appr_alg = new HierarchicalNSW<float>(&ipspace, base_number, M, efConstruction);

    appr_alg->addPoint(base, 0);
    #pragma omp parallel for
    for(int i = 1; i < base_number; ++i) {
        appr_alg->addPoint(base + 1ll*vecdim*i, i);
    }

    char path_index[1024] = "files/hnsw.index";
    appr_alg->saveIndex(path_index);
}

// 使用 ARM NEON 加速内积计算
// DEEP100K 使用 IP 距离：dis = 1 - sum(base[d] * query[d])
static inline float inner_product_neon(const float* base_vec, const float* query, size_t vecdim)
{
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);

    size_t d = 0;

    // 每轮处理 8 个 float，96 维向量正好循环 12 次
    for (; d + 7 < vecdim; d += 8) {
        float32x4_t b0 = vld1q_f32(base_vec + d);
        float32x4_t q0 = vld1q_f32(query + d);

        float32x4_t b1 = vld1q_f32(base_vec + d + 4);
        float32x4_t q1 = vld1q_f32(query + d + 4);

        sum0 = vmlaq_f32(sum0, b0, q0);
        sum1 = vmlaq_f32(sum1, b1, q1);
    }

    float32x4_t sum = vaddq_f32(sum0, sum1);

    float tmp[4];
    vst1q_f32(tmp, sum);

    float result = tmp[0] + tmp[1] + tmp[2] + tmp[3];

    // 处理剩余维度。DEEP100K 的 vecdim = 96，一般不会进入这里
    for (; d < vecdim; ++d) {
        result += base_vec[d] * query[d];
    }

    return result;
}


// Flat-NEON 搜索版本：返回值类型保持和 flat_search 完全一致
std::priority_queue<std::pair<float, uint32_t> > flat_search_neon(
    float* base,
    float* query,
    size_t base_number,
    size_t vecdim,
    size_t k
) {
    std::priority_queue<std::pair<float, uint32_t> > q;

    for (uint32_t i = 0; i < base_number; ++i) {
        const float* base_vec = base + (size_t)i * vecdim;

        float dis = 1.0f - inner_product_neon(base_vec, query, vecdim);

        if (q.size() < k) {
            q.push({dis, i});
        } else {
            if (dis < q.top().first) {
                q.pop();
                q.push({dis, i});
            }
        }
    }

    return q;
}

// ===================== SQ-SIMD 第一版：int8 粗排 + float 精排 =====================

// 计算全局对称量化 scale
static inline float compute_symmetric_scale(const float* data, size_t total)
{
    float max_abs = 0.0f;
    for (size_t i = 0; i < total; ++i) {
        float v = std::fabs(data[i]);
        if (v > max_abs) {
            max_abs = v;
        }
    }

    if (max_abs < 1e-12f) {
        return 1.0f;
    }

    return max_abs / 127.0f;
}


// 将单个 float 值量化为 int8
static inline int8_t quantize_one_float(float x, float scale)
{
    int v = (int)std::round(x / scale);

    if (v > 127) {
        v = 127;
    }
    if (v < -127) {
        v = -127;
    }

    return (int8_t)v;
}


// 量化整个 base 数据集，作为离线预处理
int8_t* quantize_base_int8(const float* base, size_t base_number, size_t vecdim, float base_scale)
{
    size_t total = base_number * vecdim;
    int8_t* base_i8 = new int8_t[total];

    for (size_t i = 0; i < total; ++i) {
        base_i8[i] = quantize_one_float(base[i], base_scale);
    }

    return base_i8;
}


// 每个 query 单独量化，使用 query 自身 scale
void quantize_query_int8(const float* query, size_t vecdim, int8_t* query_i8)
{
    float query_scale = compute_symmetric_scale(query, vecdim);

    for (size_t i = 0; i < vecdim; ++i) {
        query_i8[i] = quantize_one_float(query[i], query_scale);
    }
}


// int8 NEON 内积：每轮处理16个int8
static inline int32_t inner_product_i8_neon(const int8_t* base_vec, const int8_t* query, size_t vecdim)
{
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);

    size_t d = 0;

    for (; d + 15 < vecdim; d += 16) {
        int8x16_t b = vld1q_s8(base_vec + d);
        int8x16_t q = vld1q_s8(query + d);

        int16x8_t mul_low = vmull_s8(vget_low_s8(b), vget_low_s8(q));
        int16x8_t mul_high = vmull_s8(vget_high_s8(b), vget_high_s8(q));

        acc0 = vpadalq_s16(acc0, mul_low);
        acc1 = vpadalq_s16(acc1, mul_high);
    }

    int32x4_t acc = vaddq_s32(acc0, acc1);

    int32_t tmp[4];
    vst1q_s32(tmp, acc);

    int32_t result = tmp[0] + tmp[1] + tmp[2] + tmp[3];

    for (; d < vecdim; ++d) {
        result += (int32_t)base_vec[d] * (int32_t)query[d];
    }

    return result;
}


// SQ 搜索：int8粗排Top-p，再用原始float NEON精排Top-k
std::priority_queue<std::pair<float, uint32_t> > flat_search_sq(
    float* base,
    int8_t* base_i8,
    float* query,
    size_t base_number,
    size_t vecdim,
    size_t k,
    size_t top_p
) {
    if (top_p < k) {
        top_p = k;
    }
    if (top_p > base_number) {
        top_p = base_number;
    }

    // 1. 量化 query
    std::vector<int8_t> query_i8(vecdim);
    quantize_query_int8(query, vecdim, query_i8.data());

    // 2. int8 粗排，分数越大表示内积越大、距离越近
    typedef std::pair<int32_t, uint32_t> ScoreId;
    std::priority_queue<ScoreId, std::vector<ScoreId>, std::greater<ScoreId> > coarse_heap;

    for (uint32_t i = 0; i < base_number; ++i) {
        const int8_t* base_vec_i8 = base_i8 + (size_t)i * vecdim;
        int32_t score = inner_product_i8_neon(base_vec_i8, query_i8.data(), vecdim);

        if (coarse_heap.size() < top_p) {
            coarse_heap.push({score, i});
        } else {
            if (score > coarse_heap.top().first) {
                coarse_heap.pop();
                coarse_heap.push({score, i});
            }
        }
    }

    // 3. 收集粗排候选
    std::vector<uint32_t> candidates;
    candidates.reserve(top_p);

    while (!coarse_heap.empty()) {
        candidates.push_back(coarse_heap.top().second);
        coarse_heap.pop();
    }

    // 4. 对 Top-p 候选使用原始 float NEON 精排
    std::priority_queue<std::pair<float, uint32_t> > final_q;

    for (size_t t = 0; t < candidates.size(); ++t) {
        uint32_t idx = candidates[t];
        const float* base_vec = base + (size_t)idx * vecdim;

        float dis = 1.0f - inner_product_neon(base_vec, query, vecdim);

        if (final_q.size() < k) {
            final_q.push({dis, idx});
        } else {
            if (dis < final_q.top().first) {
                final_q.pop();
                final_q.push({dis, idx});
            }
        }
    }

    return final_q;
}

// ===================== PQ-ADC 第一版 =====================
// 维度 vecdim = 96，这里切成 4 个子空间，每个子空间 24 维
// Ks = 256，表示每个子空间有 256 个聚类中心，可以用 uint8_t 编码
const size_t PQ_M = 8;
const size_t PQ_KS = 256;
const size_t PQ_TRAIN_SAMPLE = 2048;  // 训练 codebook 的采样数，太大构建会慢
const size_t PQ_ITERS = 4;            // KMeans 迭代次数，第一版先少一点

const int PQ_OMP_THREADS = 4;  // 先测4线程，后面再试2/8

struct PQIndex {
    size_t M;
    size_t Ks;
    size_t subdim;

    // codebook[(m * Ks + c) * subdim + d]
    std::vector<float> codebook;

    // AoS布局：codes[i * M + m]
    // 第 i 个向量的 M 个 code 连续存储
    std::vector<uint8_t> codes;

    // SoA布局：codes_soa[m * base_number + i]
    // 第 m 个子空间下，所有 base 向量的 code 连续存储
    // 用于优化 ADC 查表累加阶段
    std::vector<uint8_t> codes_soa;
};
static inline float l2_distance_neon(const float* a, const float* b, size_t dim)
{
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);

    size_t d = 0;

    for (; d + 7 < dim; d += 8) {
        float32x4_t a0 = vld1q_f32(a + d);
        float32x4_t b0 = vld1q_f32(b + d);
        float32x4_t diff0 = vsubq_f32(a0, b0);
        acc0 = vmlaq_f32(acc0, diff0, diff0);

        float32x4_t a1 = vld1q_f32(a + d + 4);
        float32x4_t b1 = vld1q_f32(b + d + 4);
        float32x4_t diff1 = vsubq_f32(a1, b1);
        acc1 = vmlaq_f32(acc1, diff1, diff1);
    }

    float32x4_t acc = vaddq_f32(acc0, acc1);

    float tmp[4];
    vst1q_f32(tmp, acc);

    float result = tmp[0] + tmp[1] + tmp[2] + tmp[3];

    for (; d < dim; ++d) {
        float diff = a[d] - b[d];
        result += diff * diff;
    }

    return result;
}


static inline uint8_t nearest_centroid_l2(
    const float* vec,
    const float* centroids,
    size_t Ks,
    size_t subdim
) {
    float best_dist = std::numeric_limits<float>::max();
    uint32_t best_id = 0;

    for (uint32_t c = 0; c < Ks; ++c) {
        const float* center = centroids + (size_t)c * subdim;
        float dist = l2_distance_neon(vec, center, subdim);

        if (dist < best_dist) {
            best_dist = dist;
            best_id = c;
        }
    }

    return (uint8_t)best_id;
}

void train_pq_codebooks(
    float* base,
    size_t base_number,
    size_t vecdim,
    PQIndex& pq
) {
    pq.M = PQ_M;
    pq.Ks = PQ_KS;
    pq.subdim = vecdim / PQ_M;

    pq.codebook.resize(pq.M * pq.Ks * pq.subdim);

    size_t sample_n = std::min(PQ_TRAIN_SAMPLE, base_number);

    std::vector<uint32_t> sample_ids(sample_n);
    for (size_t i = 0; i < sample_n; ++i) {
        sample_ids[i] = (uint32_t)((i * base_number) / sample_n);
    }

    for (size_t m = 0; m < pq.M; ++m) {
        float* centroids = pq.codebook.data() + (m * pq.Ks * pq.subdim);

        // 初始化中心：从样本中均匀选取 Ks 个子向量
        for (size_t c = 0; c < pq.Ks; ++c) {
            size_t sample_pos = (c * sample_n) / pq.Ks;
            uint32_t base_id = sample_ids[sample_pos];

            const float* src = base + (size_t)base_id * vecdim + m * pq.subdim;
            float* dst = centroids + c * pq.subdim;

            std::memcpy(dst, src, pq.subdim * sizeof(float));
        }

        // KMeans 迭代
        for (size_t iter = 0; iter < PQ_ITERS; ++iter) {
            std::vector<float> sums(pq.Ks * pq.subdim, 0.0f);
            std::vector<int> counts(pq.Ks, 0);

            for (size_t s = 0; s < sample_n; ++s) {
                uint32_t base_id = sample_ids[s];
                const float* vec = base + (size_t)base_id * vecdim + m * pq.subdim;

                uint8_t cid = nearest_centroid_l2(vec, centroids, pq.Ks, pq.subdim);

                float* sum_ptr = sums.data() + (size_t)cid * pq.subdim;
                for (size_t d = 0; d < pq.subdim; ++d) {
                    sum_ptr[d] += vec[d];
                }

                counts[cid]++;
            }

            for (size_t c = 0; c < pq.Ks; ++c) {
                if (counts[c] == 0) {
                    continue;
                }

                float* center = centroids + c * pq.subdim;
                float* sum_ptr = sums.data() + c * pq.subdim;

                float inv_count = 1.0f / counts[c];
                for (size_t d = 0; d < pq.subdim; ++d) {
                    center[d] = sum_ptr[d] * inv_count;
                }
            }
        }

        std::cerr << "PQ train subspace " << m << " finished\n";
    }
}

void encode_base_pq(
    float* base,
    size_t base_number,
    size_t vecdim,
    PQIndex& pq
) {
    pq.codes.resize(base_number * pq.M);

    #pragma omp parallel for
    for (int i = 0; i < (int)base_number; ++i) {
        for (size_t m = 0; m < pq.M; ++m) {
            const float* vec = base + (size_t)i * vecdim + m * pq.subdim;
            const float* centroids = pq.codebook.data() + m * pq.Ks * pq.subdim;

            uint8_t cid = nearest_centroid_l2(vec, centroids, pq.Ks, pq.subdim);
            pq.codes[(size_t)i * pq.M + m] = cid;
        }
    }

    std::cerr << "PQ base encoding finished\n";
}

void build_codes_soa(
    PQIndex& pq,
    size_t base_number
) {
    pq.codes_soa.resize(pq.M * base_number);

    #pragma omp parallel for
    for (int i = 0; i < (int)base_number; ++i) {
        for (size_t m = 0; m < pq.M; ++m) {
            pq.codes_soa[m * base_number + (size_t)i] =
                pq.codes[(size_t)i * pq.M + m];
        }
    }

    std::cerr << "PQ codes SoA layout finished\n";
}

void build_pq_index(
    float* base,
    size_t base_number,
    size_t vecdim,
    PQIndex& pq
) {
    if (vecdim % PQ_M != 0) {
        std::cerr << "vecdim must be divisible by PQ_M\n";
        return;
    }

    train_pq_codebooks(base, base_number, vecdim, pq);
    encode_base_pq(base, base_number, vecdim, pq);
    build_codes_soa(pq, base_number);

    std::cerr << "PQ index finished: M=" << pq.M
              << " Ks=" << pq.Ks
              << " subdim=" << pq.subdim << "\n";
}

void build_adc_lut(
    float* query,
    const PQIndex& pq,
    std::vector<float>& lut
) {
    lut.resize(pq.M * pq.Ks);

    for (size_t m = 0; m < pq.M; ++m) {
        const float* query_sub = query + m * pq.subdim;
        const float* centroids = pq.codebook.data() + m * pq.Ks * pq.subdim;

        for (size_t c = 0; c < pq.Ks; ++c) {
            const float* center = centroids + c * pq.subdim;

            // 使用内积作为近似相似度，分数越大越好
            float score = inner_product_neon(center, query_sub, pq.subdim);
            lut[m * pq.Ks + c] = score;
        }
    }
}


std::priority_queue<std::pair<float, uint32_t> > flat_search_pq_adc(
    float* base,
    float* query,
    size_t base_number,
    size_t vecdim,
    size_t k,
    size_t top_p,
    const PQIndex& pq
) {
    if (top_p < k) {
        top_p = k;
    }

    if (top_p > base_number) {
        top_p = base_number;
    }

    // 1. 构建 ADC LUT：M × Ks
    std::vector<float> lut;
    build_adc_lut(query, pq, lut);

    // 2. 查表粗排：分数越大越好
    typedef std::pair<float, uint32_t> ScoreId;
    std::priority_queue<ScoreId, std::vector<ScoreId>, std::greater<ScoreId> > coarse_heap;

    for (uint32_t i = 0; i < base_number; ++i) {
        float score = 0.0f;

        const uint8_t* code = pq.codes.data() + (size_t)i * pq.M;

        for (size_t m = 0; m < pq.M; ++m) {
            uint8_t cid = code[m];
            score += lut[m * pq.Ks + cid];
        }

        if (coarse_heap.size() < top_p) {
            coarse_heap.push({score, i});
        } else {
            if (score > coarse_heap.top().first) {
                coarse_heap.pop();
                coarse_heap.push({score, i});
            }
        }
    }

    // 3. 收集 Top-p 候选
    std::vector<uint32_t> candidates;
    candidates.reserve(top_p);

    while (!coarse_heap.empty()) {
        candidates.push_back(coarse_heap.top().second);
        coarse_heap.pop();
    }

    // 4. 用原始 float NEON 精排，返回最终 Top-k
    std::priority_queue<std::pair<float, uint32_t> > final_q;

    for (size_t t = 0; t < candidates.size(); ++t) {
        uint32_t idx = candidates[t];
        const float* base_vec = base + (size_t)idx * vecdim;

        float dis = 1.0f - inner_product_neon(base_vec, query, vecdim);

        if (final_q.size() < k) {
            final_q.push({dis, idx});
        } else {
            if (dis < final_q.top().first) {
                final_q.pop();
                final_q.push({dis, idx});
            }
        }
    }

    return final_q;
}

// ===================== PQ ADC 查表累加优化版：SoA + block =====================
// 优化目标：
// 1. 使用 codes_soa[m * base_number + i]，让同一子空间下的 code 连续访问
// 2. 每次处理一个 block 的多个 base 向量，提高缓存友好性
// 3. 仍然保留 Top-p 粗排 + float NEON 精排流程
std::priority_queue<std::pair<float, uint32_t> > flat_search_pq_adc_soa_block(
    float* base,
    float* query,
    size_t base_number,
    size_t vecdim,
    size_t k,
    size_t top_p,
    const PQIndex& pq
) {
    if (top_p < k) {
        top_p = k;
    }

    if (top_p > base_number) {
        top_p = base_number;
    }

    // 1. 构建 ADC LUT：M × Ks
    std::vector<float> lut;
    build_adc_lut(query, pq, lut);

    typedef std::pair<float, uint32_t> ScoreId;
    std::priority_queue<ScoreId, std::vector<ScoreId>, std::greater<ScoreId> > coarse_heap;

    const size_t BLOCK = 64;
    float block_score[BLOCK];

    // 2. block 化查表累加
    for (size_t start = 0; start < base_number; start += BLOCK) {
        size_t block_size = std::min(BLOCK, base_number - start);

        for (size_t t = 0; t < block_size; ++t) {
            block_score[t] = 0.0f;
        }

        // 外层遍历子空间 m
        // 对每个 m，codes_soa[m * base_number + start ... start+block_size) 连续访问
        for (size_t m = 0; m < pq.M; ++m) {
            const uint8_t* code_m = pq.codes_soa.data() + m * base_number + start;
            const float* lut_m = lut.data() + m * pq.Ks;

            for (size_t t = 0; t < block_size; ++t) {
                uint8_t cid = code_m[t];
                block_score[t] += lut_m[cid];
            }
        }

        // 3. 用 block 内分数更新 Top-p 小根堆
        for (size_t t = 0; t < block_size; ++t) {
            uint32_t idx = (uint32_t)(start + t);
            float score = block_score[t];

            if (coarse_heap.size() < top_p) {
                coarse_heap.push({score, idx});
            } else {
                if (score > coarse_heap.top().first) {
                    coarse_heap.pop();
                    coarse_heap.push({score, idx});
                }
            }
        }
    }

    // 4. 收集 Top-p 候选
    std::vector<uint32_t> candidates;
    candidates.reserve(top_p);

    while (!coarse_heap.empty()) {
        candidates.push_back(coarse_heap.top().second);
        coarse_heap.pop();
    }

    // 5. 用原始 float NEON 精排，返回最终 Top-k
    std::priority_queue<std::pair<float, uint32_t> > final_q;

    for (size_t t = 0; t < candidates.size(); ++t) {
        uint32_t idx = candidates[t];
        const float* base_vec = base + (size_t)idx * vecdim;

        float dis = 1.0f - inner_product_neon(base_vec, query, vecdim);

        if (final_q.size() < k) {
            final_q.push({dis, idx});
        } else {
            if (dis < final_q.top().first) {
                final_q.pop();
                final_q.push({dis, idx});
            }
        }
    }

    return final_q;
}

// ===================== PQ ADC 优化版：SoA + block + OpenMP跨向量并行 =====================
// 优化目标：
// 1. 继续使用 codes_soa，保持同一子空间下 code 连续访问。
// 2. 将 base 向量划分给多个线程，每个线程独立做查表累加。
// 3. 每个线程维护局部 Top-p，最后合并为全局 Top-p。
// 4. 不改变 PQ score 计算方式，因此 recall 理论上应保持不变。
std::priority_queue<std::pair<float, uint32_t> > flat_search_pq_adc_soa_block_omp(
    float* base,
    float* query,
    size_t base_number,
    size_t vecdim,
    size_t k,
    size_t top_p,
    const PQIndex& pq
) {
    if (top_p < k) {
        top_p = k;
    }

    if (top_p > base_number) {
        top_p = base_number;
    }

    // 1. 构建 ADC LUT
    std::vector<float> lut;
    build_adc_lut(query, pq, lut);

    typedef std::pair<float, uint32_t> ScoreId;
    typedef std::priority_queue<ScoreId, std::vector<ScoreId>, std::greater<ScoreId> > MinHeap;

    int max_threads = omp_get_max_threads();
    int num_threads = PQ_OMP_THREADS;
    if (num_threads > max_threads) {
        num_threads = max_threads;
    }
    if (num_threads < 1) {
        num_threads = 1;
    }

    std::vector<std::vector<ScoreId> > local_candidates(num_threads);

    const size_t BLOCK = 64;

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();

        size_t begin = base_number * (size_t)tid / (size_t)num_threads;
        size_t end = base_number * (size_t)(tid + 1) / (size_t)num_threads;

        MinHeap local_heap;
        float block_score[BLOCK];

        for (size_t start = begin; start < end; start += BLOCK) {
            size_t block_size = std::min(BLOCK, end - start);

            for (size_t t = 0; t < block_size; ++t) {
                block_score[t] = 0.0f;
            }

            // SoA + block 查表累加
            for (size_t m = 0; m < pq.M; ++m) {
                const uint8_t* code_m = pq.codes_soa.data() + m * base_number + start;
                const float* lut_m = lut.data() + m * pq.Ks;

                for (size_t t = 0; t < block_size; ++t) {
                    uint8_t cid = code_m[t];
                    block_score[t] += lut_m[cid];
                }
            }

            // 更新线程局部 Top-p
            for (size_t t = 0; t < block_size; ++t) {
                uint32_t idx = (uint32_t)(start + t);
                float score = block_score[t];

                if (local_heap.size() < top_p) {
                    local_heap.push({score, idx});
                } else {
                    if (score > local_heap.top().first) {
                        local_heap.pop();
                        local_heap.push({score, idx});
                    }
                }
            }
        }

        local_candidates[tid].reserve(local_heap.size());
        while (!local_heap.empty()) {
            local_candidates[tid].push_back(local_heap.top());
            local_heap.pop();
        }
    }

    // 2. 合并各线程局部 Top-p，得到全局 Top-p
    MinHeap global_heap;

    for (int tid = 0; tid < num_threads; ++tid) {
        for (size_t i = 0; i < local_candidates[tid].size(); ++i) {
            const ScoreId& item = local_candidates[tid][i];

            if (global_heap.size() < top_p) {
                global_heap.push(item);
            } else {
                if (item.first > global_heap.top().first) {
                    global_heap.pop();
                    global_heap.push(item);
                }
            }
        }
    }

    std::vector<uint32_t> candidates;
    candidates.reserve(top_p);

    while (!global_heap.empty()) {
        candidates.push_back(global_heap.top().second);
        global_heap.pop();
    }

    // 3. 用原始 float NEON 精排
    std::priority_queue<std::pair<float, uint32_t> > final_q;

    for (size_t t = 0; t < candidates.size(); ++t) {
        uint32_t idx = candidates[t];
        const float* base_vec = base + (size_t)idx * vecdim;

        float dis = 1.0f - inner_product_neon(base_vec, query, vecdim);

        if (final_q.size() < k) {
            final_q.push({dis, idx});
        } else {
            if (dis < final_q.top().first) {
                final_q.pop();
                final_q.push({dis, idx});
            }
        }
    }

    return final_q;
}

int main(int argc, char *argv[])
{
    omp_set_dynamic(0);
    omp_set_num_threads(PQ_OMP_THREADS);

    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;

    std::string data_path = "/anndata/"; 
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    //float base_scale = compute_symmetric_scale(base, base_number * vecdim);
    //int8_t* base_i8 = quantize_base_int8(base, base_number, vecdim, base_scale);
    //std::cerr << "SQ base quantization finished, base_scale: " << base_scale << "\n";
    PQIndex pq_index;
    build_pq_index(base, base_number, vecdim, pq_index);
    // 只测试前2000条查询
    test_number = 2000;

    const size_t k = 10;
    //const size_t sq_p = 50; // SQ粗排保留候选数，可后续测试 100/200/500/1000/2000
    const size_t pq_p =800; // 先用 1000，跑通后再调 50/100/200/500/2000

    std::vector<SearchResult> results;
    results.resize(test_number);

    // 如果你需要保存索引，可以在这里添加你需要的函数，你可以将下面的注释删除来查看pbs是否将build.index返回到你的files目录中
    // 要保存的目录必须是files/*
    // 每个人的目录空间有限，不需要的索引请及时删除，避免占空间太大
    // 不建议在正式测试查询时同时构建索引，否则性能波动会较大
    // 下面是一个构建hnsw索引的示例
    // build_index(base, base_number, vecdim);

    
    // 查询测试代码
    for(int i = 0; i < test_number; ++i) {
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        int ret = gettimeofday(&val, NULL);

        // 该文件已有代码中你只能修改该函数的调用方式
        // 可以任意修改函数名，函数参数或者改为调用成员函数，但是不能修改函数返回值。
        
        //auto res = flat_search_neon(base, test_query + i*vecdim, base_number, vecdim, k);
        //auto res = flat_search_sq(base, base_i8, test_query + i*vecdim, base_number, vecdim, k, sq_p);
        //auto res = flat_search_pq_adc(base, test_query + i*vecdim, base_number, vecdim, k, pq_p, pq_index);
        //auto res = flat_search_pq_adc_soa_block(base, test_query + i*vecdim, base_number, vecdim, k, pq_p, pq_index);
        
        auto res = flat_search_pq_adc_soa_block_omp(
    base,
    test_query + i*vecdim,
    base_number,
    vecdim,
    k,
    pq_p,
    pq_index
);

        struct timeval newVal;
        ret = gettimeofday(&newVal, NULL);
        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec) - (val.tv_sec * Converter + val.tv_usec);

        std::set<uint32_t> gtset;
        for(int j = 0; j < k; ++j){
            int t = test_gt[j + i*test_gt_d];
            gtset.insert(t);
        }

        size_t acc = 0;
        while (res.size()) {   
            int x = res.top().second;
            if(gtset.find(x) != gtset.end()){
                ++acc;
            }
            res.pop();
        }
        float recall = (float)acc/k;

        results[i] = {recall, diff};
    }

    float avg_recall = 0, avg_latency = 0;
    for(int i = 0; i < test_number; ++i) {
        avg_recall += results[i].recall;
        avg_latency += results[i].latency;
    }

    // 浮点误差可能导致一些精确算法平均recall不是1
    std::cout << "average recall: "<<avg_recall / test_number<<"\n";
    std::cout << "average latency (us): "<<avg_latency / test_number<<"\n";
    //delete[] base_i8;
    return 0;
}
