// PufferFly v0.1 — native CUDA MaleCNS environment for PufferLib 5.0.
//
// The policy action is intentionally ignored in BIO_FROZEN mode. Perception ->
// action must pass through the connectome. Reward is evaluation telemetry only.
#ifndef PUFFER_PUFFERFLY_GPU_CU
#define PUFFER_PUFFERFLY_GPU_CU

#define PUF_BACKEND PUF_GPU

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef __nv_bfloat16 obs_t;
#include "pufferenv.h"

#define ACT_SIZES {1}
#define NUM_ATNS 1
#define OBS_SIZE 12
#define PF_BLOCK 256
#define PF_PROP_BLOCKS 2048
#define PF_GRAPH_MAGIC "PFLYv001"
#define PF_GRAPH_VERSION 1u

#define ROLE_ATTRACT_LEFT    (1u << 0)
#define ROLE_ATTRACT_RIGHT   (1u << 1)
#define ROLE_LOOM_LEFT       (1u << 2)
#define ROLE_LOOM_RIGHT      (1u << 3)
#define ROLE_DNA02_LEFT      (1u << 4)
#define ROLE_DNA02_RIGHT     (1u << 5)
#define ROLE_DNP01           (1u << 6)
#define ROLE_MOTOR_LEFT      (1u << 7)
#define ROLE_MOTOR_RIGHT     (1u << 8)

#define MOTOR_DNA02_LEFT 0
#define MOTOR_DNA02_RIGHT 1
#define MOTOR_LEFT 2
#define MOTOR_RIGHT 3
#define MOTOR_DNP01 4
#define MOTOR_CHANNELS 5

static int pf_grid(int n) {
    return (n + PF_BLOCK - 1) / PF_BLOCK;
}

#pragma pack(push, 1)
typedef struct PfGraphHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t n;
    uint64_t e;
    uint64_t off_neuron_ids;
    uint64_t off_row_ptr;
    uint64_t off_post;
    uint64_t off_weight;
    uint64_t off_nt_sign;
    uint64_t off_roles;
} PfGraphHeader;
#pragma pack(pop)

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float food;
    float predator_hits;
    float wall_hits;
    float n;
};

typedef struct Env {
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    unsigned int rng;
    float fly_x;
    float fly_y;
    float heading;
    float speed;
    float food_x;
    float food_y;
    float predator_x;
    float predator_y;
    float previous_predator_distance;
    float episode_return;
    int tick;
    int food_count;
    int predator_hits;
    int wall_hits;
} Env;

typedef struct PfConfig {
    float arena_width;
    float arena_height;
    float fly_radius;
    float food_radius;
    float predator_radius;
    float max_speed;
    float max_turn_rate;
    float predator_speed;
    float episode_seconds;
    float world_dt_ms;
    float brain_dt_ms;
    float antenna_separation;
    float odor_scale;
    float odor_half_saturation;
    float odor_hill_n;
    float loom_gain;

    float v_rest_mv;
    float v_reset_mv;
    float threshold_mv;
    float tau_mem_ms;
    float tau_syn_ms;
    float refractory_ms;
    float synapse_gain_mv;
    float sensory_gain_mv;

    float dna02_turn_scale_hz;
    float motor_half_hz;
    float dnp01_escape_threshold_hz;
    float escape_speed;

    float reward_food;
    float penalty_predator;
    float penalty_wall;
    float time_penalty_per_second;

    int brain_substeps;
    int episode_ticks;
} PfConfig;

__constant__ PfConfig d_pf_cfg;

typedef struct PfGraphDevice {
    uint64_t n;
    uint64_t e;
    uint64_t* row_ptr;
    uint32_t* post;
    uint32_t* weight;
    int8_t* nt_sign;
    uint32_t* roles;
} PfGraphDevice;

typedef struct PfClient {
    int width;
    int height;
} PfClient;

static struct PfGpuState {
    Env* envs;
    int num_envs;
    int total_cells;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;

    PfGraphDevice graph;
    float* voltage;
    float* syn_current;
    float* refractory;
    uint8_t* spikes;
    float* sensory;        // [env, attract_l, attract_r, loom_l, loom_r]
    uint32_t* motor_accum; // [env, 5], spike counts for current world step
    int* role_counts_dev;  // [5], immutable motor population sizes

    int* active_flat;
    int* active_count;
    void* select_temp;
    size_t select_temp_bytes;

    int role_counts[MOTOR_CHANNELS];
    PfConfig cfg;
    PfClient* client;
} g_pf;

static void pf_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "PufferFly CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

static void pf_read_exact(FILE* fp, uint64_t offset, void* dst, size_t bytes, const char* label) {
    if (fseek(fp, (long)offset, SEEK_SET) != 0) {
        fprintf(stderr, "PufferFly: failed to seek %s\n", label);
        exit(1);
    }
    if (fread(dst, 1, bytes, fp) != bytes) {
        fprintf(stderr, "PufferFly: truncated graph while reading %s\n", label);
        exit(1);
    }
}

static void* pf_host_alloc(size_t bytes, const char* label) {
    void* ptr = malloc(bytes);
    if (!ptr) {
        fprintf(stderr, "PufferFly: host allocation failed for %s (%zu bytes)\n", label, bytes);
        exit(1);
    }
    return ptr;
}

static void pf_load_graph(const char* path) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr,
            "PufferFly: cannot open graph artifact '%s'. Set PUFFERFLY_GRAPH to malecns_v1.pfb.\n",
            path);
        exit(1);
    }

    PfGraphHeader header;
    if (fread(&header, 1, sizeof(header), fp) != sizeof(header)) {
        fprintf(stderr, "PufferFly: graph header is truncated\n");
        exit(1);
    }
    if (memcmp(header.magic, PF_GRAPH_MAGIC, 8) != 0 ||
            header.version != PF_GRAPH_VERSION ||
            header.header_bytes != sizeof(PfGraphHeader)) {
        fprintf(stderr, "PufferFly: incompatible graph artifact\n");
        exit(1);
    }
    if (header.n == 0 || header.e == 0 || header.n > UINT32_MAX) {
        fprintf(stderr, "PufferFly: invalid graph dimensions n=%llu e=%llu\n",
            (unsigned long long)header.n, (unsigned long long)header.e);
        exit(1);
    }

    size_t ids_bytes = (size_t)header.n * sizeof(uint64_t);
    size_t row_bytes = (size_t)(header.n + 1) * sizeof(uint64_t);
    size_t post_bytes = (size_t)header.e * sizeof(uint32_t);
    size_t weight_bytes = (size_t)header.e * sizeof(uint32_t);
    size_t sign_bytes = (size_t)header.n * sizeof(int8_t);
    size_t role_bytes = (size_t)header.n * sizeof(uint32_t);

    uint64_t* host_ids = (uint64_t*)pf_host_alloc(ids_bytes, "neuron ids");
    uint64_t* host_row = (uint64_t*)pf_host_alloc(row_bytes, "row_ptr");
    uint32_t* host_post = (uint32_t*)pf_host_alloc(post_bytes, "post");
    uint32_t* host_weight = (uint32_t*)pf_host_alloc(weight_bytes, "weight");
    int8_t* host_sign = (int8_t*)pf_host_alloc(sign_bytes, "nt_sign");
    uint32_t* host_roles = (uint32_t*)pf_host_alloc(role_bytes, "roles");

    pf_read_exact(fp, header.off_neuron_ids, host_ids, ids_bytes, "neuron_ids");
    pf_read_exact(fp, header.off_row_ptr, host_row, row_bytes, "row_ptr");
    pf_read_exact(fp, header.off_post, host_post, post_bytes, "post");
    pf_read_exact(fp, header.off_weight, host_weight, weight_bytes, "weight");
    pf_read_exact(fp, header.off_nt_sign, host_sign, sign_bytes, "nt_sign");
    pf_read_exact(fp, header.off_roles, host_roles, role_bytes, "role_flags");
    fclose(fp);

    if (host_row[0] != 0 || host_row[header.n] != header.e) {
        fprintf(stderr, "PufferFly: invalid CSR row_ptr endpoints\n");
        exit(1);
    }
    for (uint64_t i = 1; i <= header.n; ++i) {
        if (host_row[i] < host_row[i - 1]) {
            fprintf(stderr, "PufferFly: non-monotone CSR row_ptr at %llu\n", (unsigned long long)i);
            exit(1);
        }
    }

    memset(g_pf.role_counts, 0, sizeof(g_pf.role_counts));
    int sensory_counts[4] = {0, 0, 0, 0};
    for (uint64_t i = 0; i < header.n; ++i) {
        uint32_t role = host_roles[i];
        if (role & ROLE_ATTRACT_LEFT) sensory_counts[0]++;
        if (role & ROLE_ATTRACT_RIGHT) sensory_counts[1]++;
        if (role & ROLE_LOOM_LEFT) sensory_counts[2]++;
        if (role & ROLE_LOOM_RIGHT) sensory_counts[3]++;
        if (role & ROLE_DNA02_LEFT) g_pf.role_counts[MOTOR_DNA02_LEFT]++;
        if (role & ROLE_DNA02_RIGHT) g_pf.role_counts[MOTOR_DNA02_RIGHT]++;
        if (role & ROLE_MOTOR_LEFT) g_pf.role_counts[MOTOR_LEFT]++;
        if (role & ROLE_MOTOR_RIGHT) g_pf.role_counts[MOTOR_RIGHT]++;
        if (role & ROLE_DNP01) g_pf.role_counts[MOTOR_DNP01]++;
    }

    if (sensory_counts[0] == 0 || sensory_counts[1] == 0 || sensory_counts[2] == 0 || sensory_counts[3] == 0 ||
            g_pf.role_counts[MOTOR_DNA02_LEFT] == 0 || g_pf.role_counts[MOTOR_DNA02_RIGHT] == 0 ||
            g_pf.role_counts[MOTOR_LEFT] == 0 || g_pf.role_counts[MOTOR_RIGHT] == 0) {
        fprintf(stderr,
            "PufferFly: graph is missing required sensory/motor role populations. "
            "Audit MaleCNS annotations and compile with explicit role overrides; arbitrary-neuron fallback is forbidden.\n");
        exit(1);
    }

    g_pf.graph.n = header.n;
    g_pf.graph.e = header.e;
    pf_cuda_check(cudaMalloc((void**)&g_pf.graph.row_ptr, row_bytes), "malloc row_ptr");
    pf_cuda_check(cudaMalloc((void**)&g_pf.graph.post, post_bytes), "malloc post");
    pf_cuda_check(cudaMalloc((void**)&g_pf.graph.weight, weight_bytes), "malloc weight");
    pf_cuda_check(cudaMalloc((void**)&g_pf.graph.nt_sign, sign_bytes), "malloc nt_sign");
    pf_cuda_check(cudaMalloc((void**)&g_pf.graph.roles, role_bytes), "malloc roles");
    pf_cuda_check(cudaMemcpy(g_pf.graph.row_ptr, host_row, row_bytes, cudaMemcpyHostToDevice), "copy row_ptr");
    pf_cuda_check(cudaMemcpy(g_pf.graph.post, host_post, post_bytes, cudaMemcpyHostToDevice), "copy post");
    pf_cuda_check(cudaMemcpy(g_pf.graph.weight, host_weight, weight_bytes, cudaMemcpyHostToDevice), "copy weight");
    pf_cuda_check(cudaMemcpy(g_pf.graph.nt_sign, host_sign, sign_bytes, cudaMemcpyHostToDevice), "copy nt_sign");
    pf_cuda_check(cudaMemcpy(g_pf.graph.roles, host_roles, role_bytes, cudaMemcpyHostToDevice), "copy roles");

    free(host_ids);
    free(host_row);
    free(host_post);
    free(host_weight);
    free(host_sign);
    free(host_roles);
}

__device__ static inline unsigned int pf_xorshift(unsigned int* seed) {
    unsigned int x = *seed;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *seed = x ? x : 0xA341316Cu;
    return *seed;
}

__device__ static inline float pf_uniform(unsigned int* seed) {
    return (pf_xorshift(seed) & 0x00ffffffu) / 16777216.0f;
}

__device__ static inline float pf_clip(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

__device__ static inline float pf_dist(float ax, float ay, float bx, float by) {
    float dx = ax - bx;
    float dy = ay - by;
    return sqrtf(dx * dx + dy * dy);
}

__device__ static inline void pf_store_obs(obs_t* dst, float value) {
    *dst = __float2bfloat16(value);
}

__device__ static inline void pf_reset_world_state(Env* env) {
    const PfConfig* c = &d_pf_cfg;
    env->fly_x = 0.5f * c->arena_width;
    env->fly_y = 0.5f * c->arena_height;
    env->heading = (pf_uniform(&env->rng) * 2.0f - 1.0f) * 3.14159265358979323846f;
    env->speed = 0.0f;
    env->food_x = 1.0f + pf_uniform(&env->rng) * fmaxf(c->arena_width - 2.0f, 0.1f);
    env->food_y = 1.0f + pf_uniform(&env->rng) * fmaxf(c->arena_height - 2.0f, 0.1f);
    env->predator_x = 1.0f + pf_uniform(&env->rng) * fmaxf(c->arena_width - 2.0f, 0.1f);
    env->predator_y = 1.0f + pf_uniform(&env->rng) * fmaxf(c->arena_height - 2.0f, 0.1f);
    env->previous_predator_distance = pf_dist(env->fly_x, env->fly_y, env->predator_x, env->predator_y);
    env->episode_return = 0.0f;
    env->tick = 0;
    env->food_count = 0;
    env->predator_hits = 0;
    env->wall_hits = 0;
}

__device__ static inline void pf_observe(const Env* env, obs_t* obs) {
    const PfConfig* c = &d_pf_cfg;
    pf_store_obs(&obs[0], env->fly_x / c->arena_width);
    pf_store_obs(&obs[1], env->fly_y / c->arena_height);
    pf_store_obs(&obs[2], env->heading / 3.14159265358979323846f);
    pf_store_obs(&obs[3], env->speed / c->max_speed);
    pf_store_obs(&obs[4], (env->food_x - env->fly_x) / c->arena_width);
    pf_store_obs(&obs[5], (env->food_y - env->fly_y) / c->arena_height);
    pf_store_obs(&obs[6], (env->predator_x - env->fly_x) / c->arena_width);
    pf_store_obs(&obs[7], (env->predator_y - env->fly_y) / c->arena_height);
    pf_store_obs(&obs[8], env->food_count / 10.0f);
    pf_store_obs(&obs[9], env->predator_hits / 10.0f);
    pf_store_obs(&obs[10], env->wall_hits / 10.0f);
    pf_store_obs(&obs[11], env->tick / (float)c->episode_ticks);
}

__global__ void pf_reset_env_kernel(
        Env* envs, obs_t* observations, float* rewards, float* terminals, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    Env* env = &envs[idx];
    pf_reset_world_state(env);
    rewards[idx] = 0.0f;
    terminals[idx] = 0.0f;
    pf_observe(env, observations + (int64_t)idx * OBS_SIZE);
}

__global__ void pf_reset_brain_kernel(
        float* voltage, float* syn_current, float* refractory, uint8_t* spikes,
        int total_cells) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_cells) return;
    voltage[idx] = d_pf_cfg.v_rest_mv;
    syn_current[idx] = 0.0f;
    refractory[idx] = 0.0f;
    spikes[idx] = 0;
}

__global__ void pf_reset_terminal_brain_kernel(
        float* voltage, float* syn_current, float* refractory, uint8_t* spikes,
        const float* terminals, int n_neurons, int total_cells) {
    int flat = blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= total_cells) return;
    int env = flat / n_neurons;
    if (terminals[env] <= 0.0f) return;
    voltage[flat] = d_pf_cfg.v_rest_mv;
    syn_current[flat] = 0.0f;
    refractory[flat] = 0.0f;
    spikes[flat] = 0;
}

__device__ static inline float pf_odor(float distance) {
    const PfConfig* c = &d_pf_cfg;
    float concentration = c->odor_scale / (distance * distance + 1e-6f);
    float c_n = powf(concentration, c->odor_hill_n);
    float k_n = powf(c->odor_half_saturation, c->odor_hill_n);
    return c_n / (k_n + c_n);
}

__global__ void pf_sensory_kernel(const Env* envs, float* sensory, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const Env* env = &envs[idx];
    const PfConfig* c = &d_pf_cfg;

    float half = 0.5f * c->antenna_separation;
    float sx = -sinf(env->heading);
    float sy = cosf(env->heading);
    float left_x = env->fly_x + sx * half;
    float left_y = env->fly_y + sy * half;
    float right_x = env->fly_x - sx * half;
    float right_y = env->fly_y - sy * half;
    float left_odor = pf_odor(pf_dist(left_x, left_y, env->food_x, env->food_y));
    float right_odor = pf_odor(pf_dist(right_x, right_y, env->food_x, env->food_y));

    float dx = env->predator_x - env->fly_x;
    float dy = env->predator_y - env->fly_y;
    float distance = fmaxf(sqrtf(dx * dx + dy * dy), 1e-6f);
    float radius = fmaxf(c->predator_radius, 1e-6f);
    float theta = 2.0f * atanf(radius / distance);
    float prev_theta = 2.0f * atanf(radius / fmaxf(env->previous_predator_distance, 1e-6f));
    float theta_dot = fmaxf(0.0f, (theta - prev_theta) / (c->world_dt_ms * 0.001f));

    float ch = cosf(-env->heading);
    float sh = sinf(-env->heading);
    float forward = ch * dx - sh * dy;
    float lateral = sh * dx + ch * dy;
    float front_gate = fmaxf(0.0f, forward / distance);
    float loom = pf_clip(c->loom_gain * theta_dot * front_gate, 0.0f, 1.0f);
    float bearing = atan2f(lateral, fmaxf(forward, 1e-9f));
    float left_gate = 0.5f * (1.0f + sinf(bearing));
    float right_gate = 1.0f - left_gate;

    float* out = sensory + (int64_t)idx * 4;
    out[0] = left_odor;
    out[1] = right_odor;
    out[2] = loom * (0.25f + 0.75f * left_gate);
    out[3] = loom * (0.25f + 0.75f * right_gate);
}

__global__ void pf_lif_kernel(
        float* voltage,
        float* syn_current,
        float* refractory,
        uint8_t* spikes,
        const uint32_t* roles,
        const float* sensory,
        uint32_t* motor_accum,
        int n_neurons,
        int total_cells) {
    int flat = blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= total_cells) return;
    int env = flat / n_neurons;
    int neuron = flat - env * n_neurons;
    const PfConfig* c = &d_pf_cfg;

    float mem_decay = expf(-c->brain_dt_ms / c->tau_mem_ms);
    float syn_decay = expf(-c->brain_dt_ms / c->tau_syn_ms);
    float v = voltage[flat];
    float syn = syn_current[flat] * syn_decay;
    float refr = fmaxf(0.0f, refractory[flat] - c->brain_dt_ms);
    uint32_t role = roles[neuron];
    const float* s = sensory + (int64_t)env * 4;
    float drive = 0.0f;
    if (role & ROLE_ATTRACT_LEFT) drive += s[0];
    if (role & ROLE_ATTRACT_RIGHT) drive += s[1];
    if (role & ROLE_LOOM_LEFT) drive += s[2];
    if (role & ROLE_LOOM_RIGHT) drive += s[3];
    drive *= c->sensory_gain_mv;

    bool available = refractory[flat] <= 0.0f;
    float candidate = c->v_rest_mv + (v - c->v_rest_mv) * mem_decay + syn + drive;
    if (!available) candidate = c->v_reset_mv;
    bool fired = available && candidate >= c->threshold_mv;
    if (fired) {
        candidate = c->v_reset_mv;
        refr = c->refractory_ms;
        uint32_t* motor = motor_accum + (int64_t)env * MOTOR_CHANNELS;
        if (role & ROLE_DNA02_LEFT) atomicAdd(&motor[MOTOR_DNA02_LEFT], 1u);
        if (role & ROLE_DNA02_RIGHT) atomicAdd(&motor[MOTOR_DNA02_RIGHT], 1u);
        if (role & ROLE_MOTOR_LEFT) atomicAdd(&motor[MOTOR_LEFT], 1u);
        if (role & ROLE_MOTOR_RIGHT) atomicAdd(&motor[MOTOR_RIGHT], 1u);
        if (role & ROLE_DNP01) atomicAdd(&motor[MOTOR_DNP01], 1u);
    }
    voltage[flat] = candidate;
    syn_current[flat] = syn;
    refractory[flat] = refr;
    spikes[flat] = fired ? 1u : 0u;
}

__global__ void pf_propagate_kernel(
        const int* active_flat,
        const int* active_count,
        const uint64_t* row_ptr,
        const uint32_t* post,
        const uint32_t* weight,
        const int8_t* nt_sign,
        float* syn_current,
        int n_neurons) {
    int count = *active_count;
    for (int k = blockIdx.x; k < count; k += gridDim.x) {
        int flat = active_flat[k];
        int env = flat / n_neurons;
        int pre = flat - env * n_neurons;
        int sign = (int)nt_sign[pre];
        if (sign == 0) continue;
        uint64_t begin = row_ptr[pre];
        uint64_t end = row_ptr[pre + 1];
        for (uint64_t edge = begin + threadIdx.x; edge < end; edge += blockDim.x) {
            uint32_t target = post[edge];
            float contribution = (float)weight[edge] * (float)sign * d_pf_cfg.synapse_gain_mv;
            atomicAdd(&syn_current[(int64_t)env * n_neurons + target], contribution);
        }
    }
}

__device__ static inline float pf_population_rate(uint32_t spikes, int population, float world_dt_ms) {
    if (population <= 0) return 0.0f;
    return (spikes / (float)population) * (1000.0f / world_dt_ms);
}

__global__ void pf_world_step_kernel(
        Env* envs,
        const uint32_t* motor_accum,
        const int* role_counts,
        obs_t* observations,
        float* rewards,
        float* terminals,
        int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    Env* env = &envs[idx];
    const PfConfig* c = &d_pf_cfg;
    const uint32_t* motor = motor_accum + (int64_t)idx * MOTOR_CHANNELS;

    float dna_l = pf_population_rate(motor[MOTOR_DNA02_LEFT], role_counts[MOTOR_DNA02_LEFT], c->world_dt_ms);
    float dna_r = pf_population_rate(motor[MOTOR_DNA02_RIGHT], role_counts[MOTOR_DNA02_RIGHT], c->world_dt_ms);
    float motor_l = pf_population_rate(motor[MOTOR_LEFT], role_counts[MOTOR_LEFT], c->world_dt_ms);
    float motor_r = pf_population_rate(motor[MOTOR_RIGHT], role_counts[MOTOR_RIGHT], c->world_dt_ms);
    float dnp01 = pf_population_rate(motor[MOTOR_DNP01], role_counts[MOTOR_DNP01], c->world_dt_ms);

    float mean_motor = 0.5f * (motor_l + motor_r);
    float forward_speed = c->max_speed * (mean_motor / (c->motor_half_hz + mean_motor + 1e-6f));
    float turn = c->max_turn_rate * tanhf((dna_r - dna_l) / fmaxf(c->dna02_turn_scale_hz, 1e-6f));
    float escape = dnp01 >= c->dnp01_escape_threshold_hz ? c->escape_speed : 0.0f;
    float dt = c->world_dt_ms * 0.001f;

    env->heading += turn * dt;
    if (env->heading < -3.14159265358979323846f) env->heading += 6.28318530717958647692f;
    if (env->heading > 3.14159265358979323846f) env->heading -= 6.28318530717958647692f;
    env->speed = pf_clip(forward_speed + escape, 0.0f, c->max_speed + c->escape_speed);

    float nx = env->fly_x + cosf(env->heading) * env->speed * dt;
    float ny = env->fly_y + sinf(env->heading) * env->speed * dt;
    float clipped_x = pf_clip(nx, c->fly_radius, c->arena_width - c->fly_radius);
    float clipped_y = pf_clip(ny, c->fly_radius, c->arena_height - c->fly_radius);

    float reward = -c->time_penalty_per_second * dt;
    if (clipped_x != nx || clipped_y != ny) {
        env->wall_hits++;
        reward -= c->penalty_wall;
    }
    env->fly_x = clipped_x;
    env->fly_y = clipped_y;

    float current_predator_distance = pf_dist(env->fly_x, env->fly_y, env->predator_x, env->predator_y);
    env->previous_predator_distance = current_predator_distance;
    float pdx = env->fly_x - env->predator_x;
    float pdy = env->fly_y - env->predator_y;
    float pd = fmaxf(sqrtf(pdx * pdx + pdy * pdy), 1e-6f);
    float predator_step = c->predator_speed * dt;
    env->predator_x += pdx / pd * predator_step;
    env->predator_y += pdy / pd * predator_step;

    if (pf_dist(env->fly_x, env->fly_y, env->food_x, env->food_y) <= c->fly_radius + c->food_radius) {
        env->food_count++;
        reward += c->reward_food;
        env->food_x = 1.0f + pf_uniform(&env->rng) * fmaxf(c->arena_width - 2.0f, 0.1f);
        env->food_y = 1.0f + pf_uniform(&env->rng) * fmaxf(c->arena_height - 2.0f, 0.1f);
    }

    if (pf_dist(env->fly_x, env->fly_y, env->predator_x, env->predator_y) <= c->fly_radius + c->predator_radius) {
        env->predator_hits++;
        reward -= c->penalty_predator;
        env->predator_x = 1.0f + pf_uniform(&env->rng) * fmaxf(c->arena_width - 2.0f, 0.1f);
        env->predator_y = 1.0f + pf_uniform(&env->rng) * fmaxf(c->arena_height - 2.0f, 0.1f);
    }

    env->tick++;
    env->episode_return += reward;
    rewards[idx] = reward;
    terminals[idx] = 0.0f;

    if (env->tick >= c->episode_ticks) {
        terminals[idx] = 1.0f;
        env->log.perf += env->food_count - env->predator_hits;
        env->log.score += env->episode_return;
        env->log.episode_return += env->episode_return;
        env->log.episode_length += env->tick;
        env->log.food += env->food_count;
        env->log.predator_hits += env->predator_hits;
        env->log.wall_hits += env->wall_hits;
        env->log.n += 1.0f;
        pf_reset_world_state(env);
    }

    pf_observe(env, observations + (int64_t)idx * OBS_SIZE);
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "food", log->food);
    dict_set(out, "predator_hits", log->predator_hits);
    dict_set(out, "wall_hits", log->wall_hits);
    dict_set(out, "n", log->n);
}

static void pf_fill_config(PfConfig* c, Dict* kwargs) {
    memset(c, 0, sizeof(*c));
    c->arena_width = dict_get(kwargs, "arena_width");
    c->arena_height = dict_get(kwargs, "arena_height");
    c->fly_radius = dict_get(kwargs, "fly_radius");
    c->food_radius = dict_get(kwargs, "food_radius");
    c->predator_radius = dict_get(kwargs, "predator_radius");
    c->max_speed = dict_get(kwargs, "max_speed");
    c->max_turn_rate = dict_get(kwargs, "max_turn_rate");
    c->predator_speed = dict_get(kwargs, "predator_speed");
    c->episode_seconds = dict_get(kwargs, "episode_seconds");
    c->world_dt_ms = dict_get(kwargs, "world_dt_ms");
    c->brain_dt_ms = dict_get(kwargs, "brain_dt_ms");
    c->antenna_separation = dict_get(kwargs, "antenna_separation");
    c->odor_scale = dict_get(kwargs, "odor_scale");
    c->odor_half_saturation = dict_get(kwargs, "odor_half_saturation");
    c->odor_hill_n = dict_get(kwargs, "odor_hill_n");
    c->loom_gain = dict_get(kwargs, "loom_gain");

    c->v_rest_mv = dict_get(kwargs, "v_rest_mv");
    c->v_reset_mv = dict_get(kwargs, "v_reset_mv");
    c->threshold_mv = dict_get(kwargs, "threshold_mv");
    c->tau_mem_ms = dict_get(kwargs, "tau_mem_ms");
    c->tau_syn_ms = dict_get(kwargs, "tau_syn_ms");
    c->refractory_ms = dict_get(kwargs, "refractory_ms");
    c->synapse_gain_mv = dict_get(kwargs, "synapse_gain_mv");
    c->sensory_gain_mv = dict_get(kwargs, "sensory_gain_mv");

    c->dna02_turn_scale_hz = dict_get(kwargs, "dna02_turn_scale_hz");
    c->motor_half_hz = dict_get(kwargs, "motor_half_hz");
    c->dnp01_escape_threshold_hz = dict_get(kwargs, "dnp01_escape_threshold_hz");
    c->escape_speed = dict_get(kwargs, "escape_speed");

    c->reward_food = dict_get(kwargs, "reward_food");
    c->penalty_predator = dict_get(kwargs, "penalty_predator");
    c->penalty_wall = dict_get(kwargs, "penalty_wall");
    c->time_penalty_per_second = dict_get(kwargs, "time_penalty_per_second");

    if (c->arena_width <= 0 || c->arena_height <= 0 || c->world_dt_ms <= 0 || c->brain_dt_ms <= 0 ||
            c->tau_mem_ms <= 0 || c->tau_syn_ms <= 0 || c->max_speed <= 0 || c->max_turn_rate <= 0) {
        fprintf(stderr, "PufferFly: invalid non-positive environment configuration\n");
        exit(1);
    }
    float substeps = c->world_dt_ms / c->brain_dt_ms;
    c->brain_substeps = (int)roundf(substeps);
    if (fabsf(substeps - c->brain_substeps) > 1e-5f || c->brain_substeps <= 0) {
        fprintf(stderr, "PufferFly: world_dt_ms must be an integer multiple of brain_dt_ms\n");
        exit(1);
    }
    c->episode_ticks = (int)roundf(c->episode_seconds * 1000.0f / c->world_dt_ms);
    if (c->episode_ticks <= 0) {
        fprintf(stderr, "PufferFly: episode_seconds is too small\n");
        exit(1);
    }
}

Env* puf_vec_create(int n, Dict* env_kwargs,
        obs_t* observations, float* actions, float* rewards, float* terminals) {
    memset(&g_pf, 0, sizeof(g_pf));
    pf_fill_config(&g_pf.cfg, env_kwargs);
    pf_cuda_check(cudaMemcpyToSymbol(d_pf_cfg, &g_pf.cfg, sizeof(PfConfig)), "copy config");

    const char* graph_path = getenv("PUFFERFLY_GRAPH");
    if (!graph_path || !graph_path[0]) graph_path = "resources/pufferfly/malecns_v1.pfb";
    pf_load_graph(graph_path);

    if ((uint64_t)n * g_pf.graph.n > INT_MAX) {
        fprintf(stderr, "PufferFly: num_envs * neurons exceeds current int32 compaction limit\n");
        exit(1);
    }
    g_pf.num_envs = n;
    g_pf.total_cells = (int)((uint64_t)n * g_pf.graph.n);
    g_pf.observations = observations;
    g_pf.actions = actions;
    g_pf.rewards = rewards;
    g_pf.terminals = terminals;
    g_pf.stream = 0;

    Env* host_envs = (Env*)calloc((size_t)n, sizeof(Env));
    if (!host_envs) {
        fprintf(stderr, "PufferFly: host env allocation failed\n");
        exit(1);
    }
    for (int i = 0; i < n; ++i) {
        host_envs[i].num_agents = 1;
        host_envs[i].rng = (unsigned int)(i + 1);
        host_envs[i].agents[0].policy = 0;
        host_envs[i].agents[0].action_mask = NULL;
    }
    pf_cuda_check(cudaMalloc((void**)&g_pf.envs, (size_t)n * sizeof(Env)), "malloc envs");
    pf_cuda_check(cudaMemcpy(g_pf.envs, host_envs, (size_t)n * sizeof(Env), cudaMemcpyHostToDevice), "copy envs");
    free(host_envs);

    size_t cells = (size_t)g_pf.total_cells;
    pf_cuda_check(cudaMalloc((void**)&g_pf.voltage, cells * sizeof(float)), "malloc voltage");
    pf_cuda_check(cudaMalloc((void**)&g_pf.syn_current, cells * sizeof(float)), "malloc syn_current");
    pf_cuda_check(cudaMalloc((void**)&g_pf.refractory, cells * sizeof(float)), "malloc refractory");
    pf_cuda_check(cudaMalloc((void**)&g_pf.spikes, cells * sizeof(uint8_t)), "malloc spikes");
    pf_cuda_check(cudaMalloc((void**)&g_pf.sensory, (size_t)n * 4 * sizeof(float)), "malloc sensory");
    pf_cuda_check(cudaMalloc((void**)&g_pf.motor_accum, (size_t)n * MOTOR_CHANNELS * sizeof(uint32_t)), "malloc motor_accum");
    pf_cuda_check(cudaMalloc((void**)&g_pf.role_counts_dev, MOTOR_CHANNELS * sizeof(int)), "malloc role_counts");
    pf_cuda_check(cudaMemcpy(g_pf.role_counts_dev, g_pf.role_counts, MOTOR_CHANNELS * sizeof(int), cudaMemcpyHostToDevice), "copy role_counts");
    pf_cuda_check(cudaMalloc((void**)&g_pf.active_flat, cells * sizeof(int)), "malloc active_flat");
    pf_cuda_check(cudaMalloc((void**)&g_pf.active_count, sizeof(int)), "malloc active_count");

    thrust::counting_iterator<int> counting(0);
    g_pf.select_temp_bytes = 0;
    pf_cuda_check(cub::DeviceSelect::Flagged(
        NULL, g_pf.select_temp_bytes, counting, g_pf.spikes,
        g_pf.active_flat, g_pf.active_count, g_pf.total_cells, g_pf.stream), "size select temp");
    pf_cuda_check(cudaMalloc(&g_pf.select_temp, g_pf.select_temp_bytes), "malloc select temp");

    return g_pf.envs;
}

void puf_bind_stream(cudaStream_t stream) {
    g_pf.stream = stream;
}

void puf_init(Env* env, Dict*) {
    (void)env;
}

void puf_reset(Env*) {
    pf_reset_env_kernel<<<pf_grid(g_pf.num_envs), PF_BLOCK, 0, g_pf.stream>>>(
        g_pf.envs, g_pf.observations, g_pf.rewards, g_pf.terminals, g_pf.num_envs);
    pf_reset_brain_kernel<<<pf_grid(g_pf.total_cells), PF_BLOCK, 0, g_pf.stream>>>(
        g_pf.voltage, g_pf.syn_current, g_pf.refractory, g_pf.spikes, g_pf.total_cells);
    pf_cuda_check(cudaMemsetAsync(g_pf.motor_accum, 0,
        (size_t)g_pf.num_envs * MOTOR_CHANNELS * sizeof(uint32_t), g_pf.stream), "reset motor_accum");
}

void puf_step(Env*) {
    pf_cuda_check(cudaMemsetAsync(g_pf.motor_accum, 0,
        (size_t)g_pf.num_envs * MOTOR_CHANNELS * sizeof(uint32_t), g_pf.stream), "zero motor_accum");

    pf_sensory_kernel<<<pf_grid(g_pf.num_envs), PF_BLOCK, 0, g_pf.stream>>>(
        g_pf.envs, g_pf.sensory, g_pf.num_envs);

    thrust::counting_iterator<int> counting(0);
    for (int substep = 0; substep < g_pf.cfg.brain_substeps; ++substep) {
        pf_lif_kernel<<<pf_grid(g_pf.total_cells), PF_BLOCK, 0, g_pf.stream>>>(
            g_pf.voltage,
            g_pf.syn_current,
            g_pf.refractory,
            g_pf.spikes,
            g_pf.graph.roles,
            g_pf.sensory,
            g_pf.motor_accum,
            (int)g_pf.graph.n,
            g_pf.total_cells);

        pf_cuda_check(cub::DeviceSelect::Flagged(
            g_pf.select_temp,
            g_pf.select_temp_bytes,
            counting,
            g_pf.spikes,
            g_pf.active_flat,
            g_pf.active_count,
            g_pf.total_cells,
            g_pf.stream), "compact spikes");

        pf_propagate_kernel<<<PF_PROP_BLOCKS, 128, 0, g_pf.stream>>>(
            g_pf.active_flat,
            g_pf.active_count,
            g_pf.graph.row_ptr,
            g_pf.graph.post,
            g_pf.graph.weight,
            g_pf.graph.nt_sign,
            g_pf.syn_current,
            (int)g_pf.graph.n);
    }

    pf_world_step_kernel<<<pf_grid(g_pf.num_envs), PF_BLOCK, 0, g_pf.stream>>>(
        g_pf.envs,
        g_pf.motor_accum,
        g_pf.role_counts_dev,
        g_pf.observations,
        g_pf.rewards,
        g_pf.terminals,
        g_pf.num_envs);

    pf_reset_terminal_brain_kernel<<<pf_grid(g_pf.total_cells), PF_BLOCK, 0, g_pf.stream>>>(
        g_pf.voltage,
        g_pf.syn_current,
        g_pf.refractory,
        g_pf.spikes,
        g_pf.terminals,
        (int)g_pf.graph.n,
        g_pf.total_cells);
}

void puf_close(Env*) {
    if (g_pf.client) {
        CloseWindow();
        free(g_pf.client);
        g_pf.client = NULL;
    }
    cudaFree(g_pf.envs);
    cudaFree(g_pf.graph.row_ptr);
    cudaFree(g_pf.graph.post);
    cudaFree(g_pf.graph.weight);
    cudaFree(g_pf.graph.nt_sign);
    cudaFree(g_pf.graph.roles);
    cudaFree(g_pf.voltage);
    cudaFree(g_pf.syn_current);
    cudaFree(g_pf.refractory);
    cudaFree(g_pf.spikes);
    cudaFree(g_pf.sensory);
    cudaFree(g_pf.motor_accum);
    cudaFree(g_pf.role_counts_dev);
    cudaFree(g_pf.active_flat);
    cudaFree(g_pf.active_count);
    cudaFree(g_pf.select_temp);
    memset(&g_pf, 0, sizeof(g_pf));
}

void puf_render(Env*) {
    if (!g_pf.envs || g_pf.num_envs < 1) return;
    if (g_pf.stream) cudaStreamSynchronize(g_pf.stream);
    Env h;
    cudaMemcpy(&h, g_pf.envs, sizeof(Env), cudaMemcpyDeviceToHost);
    const PfConfig* c = &g_pf.cfg;
    const int width = 900;
    const int height = 900;
    if (!g_pf.client) {
        g_pf.client = (PfClient*)calloc(1, sizeof(PfClient));
        g_pf.client->width = width;
        g_pf.client->height = height;
        InitWindow(width, height, "PufferFly — MaleCNS BIO_FROZEN");
        SetTargetFPS((int)fmaxf(1.0f, 1000.0f / c->world_dt_ms));
    }
    if (IsKeyDown(KEY_ESCAPE)) exit(0);
    if (IsKeyPressed(KEY_TAB)) ToggleFullscreen();

    float sx = width / c->arena_width;
    float sy = height / c->arena_height;
    BeginDrawing();
    ClearBackground((Color){10, 14, 18, 255});
    DrawCircle((int)(h.food_x * sx), (int)(h.food_y * sy), 10, GREEN);
    DrawCircle((int)(h.predator_x * sx), (int)(h.predator_y * sy), 16, RED);
    DrawCircle((int)(h.fly_x * sx), (int)(h.fly_y * sy), 8, YELLOW);
    DrawLine(
        (int)(h.fly_x * sx), (int)(h.fly_y * sy),
        (int)((h.fly_x + cosf(h.heading) * 0.5f) * sx),
        (int)((h.fly_y + sinf(h.heading) * 0.5f) * sy),
        WHITE);
    DrawText(TextFormat("food %d  predator hits %d  wall hits %d", h.food_count, h.predator_hits, h.wall_hits), 12, 12, 20, WHITE);
    DrawText("BIO_FROZEN: policy action ignored", 12, 38, 20, SKYBLUE);
    EndDrawing();
    puf_web_vsync();
}

#endif
