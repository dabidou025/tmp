#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <glm/common.hpp>
#include <nlohmann/json.hpp>
#include "FastNoiseLite.h"

using json = nlohmann::json;

enum class Op {
    Constant,
    Noise2D,
    Noise3D,
    Add,
    Mul,
    Invert,
    Mix,
    Uniform2D,
    Uniform3D
};

enum class Domain {
    D2,
    D3
};

struct SamplePos {
    int x = 0;
    int y = 0;
    int z = 0;
};

struct NodeDef {
    std::string id;
    Op op = Op::Constant;
    std::vector<std::string> inputs;

    float value = 0.0f;

    int seed = 1337;
    float frequency = 0.01f;
    FastNoiseLite::NoiseType noiseType = FastNoiseLite::NoiseType_OpenSimplex2;

    float low = 0.0f;
    float high = 1.0f;
};

struct CompiledNode {
    Op op = Op::Constant;
    Domain domain = Domain::D2;
    int dst = -1;
    std::array<int, 3> src = { -1, -1, -1 };

    float value = 0.0f;

    int seed = 1337;
    float low = 0.0f;
    float high = 1.0f;

    FastNoiseLite noise;
};

struct TerrainEvalContext {
    int cachedX = std::numeric_limits<int>::min();
    int cachedZ = std::numeric_limits<int>::min();
    std::vector<float> scratch;

    void ensureSize(std::size_t slotCount) {
        if (scratch.size() != slotCount) {
            scratch.assign(slotCount, 0.0f);
            cachedX = std::numeric_limits<int>::min();
            cachedZ = std::numeric_limits<int>::min();
        }
    }

    void invalidateColumn() {
        cachedX = std::numeric_limits<int>::min();
        cachedZ = std::numeric_limits<int>::min();
    }
};

static Op parseOp(const std::string& text) {
    if (text == "constant") return Op::Constant;
    if (text == "noise2d") return Op::Noise2D;
    if (text == "noise3d") return Op::Noise3D;
    if (text == "add") return Op::Add;
    if (text == "mul") return Op::Mul;
    if (text == "invert") return Op::Invert;
    if (text == "mix") return Op::Mix;
    if (text == "uniform2d") return Op::Uniform2D;
    if (text == "uniform3d") return Op::Uniform3D;
    throw std::runtime_error("Unknown node type: " + text);
}

static FastNoiseLite::NoiseType parseNoiseType(const std::string& text) {
    if (text == "opensimplex2") return FastNoiseLite::NoiseType_OpenSimplex2;
    if (text == "opensimplex2s") return FastNoiseLite::NoiseType_OpenSimplex2S;
    if (text == "perlin") return FastNoiseLite::NoiseType_Perlin;
    if (text == "value") return FastNoiseLite::NoiseType_Value;
    if (text == "valuecubic") return FastNoiseLite::NoiseType_ValueCubic;
    if (text == "cellular") return FastNoiseLite::NoiseType_Cellular;
    throw std::runtime_error("Unknown noise_type: " + text);
}

static std::size_t expectedInputCount(Op op) {
    switch (op) {
    case Op::Constant: return 0;
    case Op::Noise2D: return 0;
    case Op::Noise3D: return 0;
    case Op::Uniform2D: return 0;
    case Op::Uniform3D: return 0;
    case Op::Add: return 2;
    case Op::Mul: return 2;
    case Op::Invert: return 1;
    case Op::Mix: return 3;
    }
    throw std::runtime_error("Unhandled op");
}

static Domain combineDomains(Domain a, Domain b) {
    return (a == Domain::D3 || b == Domain::D3) ? Domain::D3 : Domain::D2;
}

struct DeterministicRandom {
    static std::uint64_t mix64(std::uint64_t v) {
        v ^= v >> 30;
        v *= 0xbf58476d1ce4e5b9ULL;
        v ^= v >> 27;
        v *= 0x94d049bb133111ebULL;
        v ^= v >> 31;
        return v;
    }

    static std::uint64_t hash2D(int seed, int x, int z) {
        std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed));
        h = mix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)));
        h = mix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(z)));
        return h;
    }

    static std::uint64_t hash3D(int seed, int x, int y, int z) {
        std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed));
        h = mix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)));
        h = mix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(y)));
        h = mix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(z)));
        return h;
    }

    static float toUnitFloat(std::uint64_t bits) {
        const double scale = 1.0 / static_cast<double>(std::numeric_limits<std::uint64_t>::max());
        return static_cast<float>(static_cast<double>(bits) * scale);
    }

    static float uniform2D(int seed, int x, int z, float low, float high) {
        const float t = toUnitFloat(hash2D(seed, x, z));
        return low + (high - low) * t;
    }

    static float uniform3D(int seed, int x, int y, int z, float low, float high) {
        const float t = toUnitFloat(hash3D(seed, x, y, z));
        return low + (high - low) * t;
    }
};

class TerrainProgram {
public:
    static TerrainProgram fromJson(const json& root) {
        TerrainProgram program;
        program.parse(root);
        program.compile();
        return program;
    }

    float evaluate(const SamplePos& pos, TerrainEvalContext& ctx) const {
        ctx.ensureSize(slotCount_);

        if (ctx.cachedX != pos.x || ctx.cachedZ != pos.z) {
            run2DPass(pos.x, pos.z, ctx.scratch);
            ctx.cachedX = pos.x;
            ctx.cachedZ = pos.z;
        }

        run3DPass(pos.x, pos.y, pos.z, ctx.scratch);
        return ctx.scratch[outputSlot_];
    }

    std::size_t slotCount() const noexcept {
        return slotCount_;
    }

private:
    std::vector<NodeDef> defs_;
    std::unordered_map<std::string, int> defIndexById_;

    std::vector<CompiledNode> topoNodes_;
    std::vector<CompiledNode> pass2D_;
    std::vector<CompiledNode> pass3D_;

    std::string outputId_;
    int outputSlot_ = -1;
    std::size_t slotCount_ = 0;

    void parse(const json& root) {
        if (!root.contains("nodes") || !root["nodes"].is_array()) {
            throw std::runtime_error("JSON must contain a 'nodes' array");
        }
        if (!root.contains("output") || !root["output"].is_string()) {
            throw std::runtime_error("JSON must contain an 'output' string");
        }

        defs_.clear();
        defIndexById_.clear();
        outputId_ = root.at("output").get<std::string>();

        for (const auto& item : root.at("nodes")) {
            NodeDef def;
            def.id = item.at("id").get<std::string>();
            def.op = parseOp(item.at("type").get<std::string>());

            if (item.contains("inputs")) {
                def.inputs = item.at("inputs").get<std::vector<std::string>>();
            }

            if (def.op == Op::Constant) {
                def.value = item.at("value").get<float>();
            }

            if (def.op == Op::Noise2D || def.op == Op::Noise3D) {
                def.seed = item.value("seed", 1337);
                def.frequency = item.value("frequency", 0.01f);
                if (item.contains("noise_type")) {
                    def.noiseType = parseNoiseType(item.at("noise_type").get<std::string>());
                }
            }

            if (def.op == Op::Uniform2D || def.op == Op::Uniform3D) {
                def.seed = item.value("seed", 1337);
                def.low = item.value("low", 0.0f);
                def.high = item.value("high", 1.0f);
            }

            if (defIndexById_.contains(def.id)) {
                throw std::runtime_error("Duplicate node id: " + def.id);
            }

            defIndexById_[def.id] = static_cast<int>(defs_.size());
            defs_.push_back(std::move(def));
        }

        if (!defIndexById_.contains(outputId_)) {
            throw std::runtime_error("Output node not found: " + outputId_);
        }

        validateDefinitions();
    }

    void validateDefinitions() const {
        for (const NodeDef& def : defs_) {
            const std::size_t expected = expectedInputCount(def.op);
            if (def.inputs.size() != expected) {
                throw std::runtime_error(
                    "Node '" + def.id + "' has wrong input count: expected "
                    + std::to_string(expected) + ", got "
                    + std::to_string(def.inputs.size())
                );
            }

            for (const std::string& inputId : def.inputs) {
                if (!defIndexById_.contains(inputId)) {
                    throw std::runtime_error(
                        "Node '" + def.id + "' references missing input '" + inputId + "'"
                    );
                }
            }

            if ((def.op == Op::Uniform2D || def.op == Op::Uniform3D) && def.low > def.high) {
                throw std::runtime_error(
                    "Node '" + def.id + "' has invalid uniform range: low > high"
                );
            }
        }
    }

    void compile() {
        const int nodeCount = static_cast<int>(defs_.size());

        std::vector<int> indegree(nodeCount, 0);
        std::vector<std::vector<int>> dependents(nodeCount);

        for (int i = 0; i < nodeCount; ++i) {
            indegree[i] = static_cast<int>(defs_[i].inputs.size());
            for (const std::string& inputId : defs_[i].inputs) {
                const int dep = defIndexById_.at(inputId);
                dependents[dep].push_back(i);
            }
        }

        std::queue<int> ready;
        for (int i = 0; i < nodeCount; ++i) {
            if (indegree[i] == 0) {
                ready.push(i);
            }
        }

        std::vector<int> topoOrder;
        topoOrder.reserve(nodeCount);

        while (!ready.empty()) {
            const int current = ready.front();
            ready.pop();
            topoOrder.push_back(current);

            for (int next : dependents[current]) {
                --indegree[next];
                if (indegree[next] == 0) {
                    ready.push(next);
                }
            }
        }

        if (static_cast<int>(topoOrder.size()) != nodeCount) {
            throw std::runtime_error("Graph contains a cycle");
        }

        topoNodes_.clear();
        topoNodes_.reserve(defs_.size());
        pass2D_.clear();
        pass3D_.clear();

        std::unordered_map<std::string, int> slotById;
        slotById.reserve(defs_.size());

        for (int defIndex : topoOrder) {
            const NodeDef& def = defs_[defIndex];

            CompiledNode node;
            node.op = def.op;
            node.dst = static_cast<int>(topoNodes_.size());
            node.value = def.value;
            node.seed = def.seed;
            node.low = def.low;
            node.high = def.high;

            for (std::size_t i = 0; i < def.inputs.size(); ++i) {
                node.src[i] = slotById.at(def.inputs[i]);
            }

            if (def.op == Op::Noise2D || def.op == Op::Noise3D) {
                node.noise.SetSeed(def.seed);
                node.noise.SetFrequency(def.frequency);
                node.noise.SetNoiseType(def.noiseType);
            }

            node.domain = inferDomain(node, topoNodes_);
            slotById[def.id] = node.dst;
            topoNodes_.push_back(node);

            if (node.domain == Domain::D2) {
                pass2D_.push_back(node);
            } else {
                pass3D_.push_back(node);
            }
        }

        slotCount_ = topoNodes_.size();
        outputSlot_ = slotById.at(outputId_);
    }

    static Domain inferDomain(const CompiledNode& node, const std::vector<CompiledNode>& builtNodes) {
        switch (node.op) {
        case Op::Constant:
        case Op::Noise2D:
        case Op::Uniform2D:
            return Domain::D2;

        case Op::Noise3D:
        case Op::Uniform3D:
            return Domain::D3;

        case Op::Invert:
            return builtNodes.at(node.src[0]).domain;

        case Op::Add:
        case Op::Mul:
            return combineDomains(
                builtNodes.at(node.src[0]).domain,
                builtNodes.at(node.src[1]).domain
            );

        case Op::Mix:
            return combineDomains(
                combineDomains(
                    builtNodes.at(node.src[0]).domain,
                    builtNodes.at(node.src[1]).domain
                ),
                builtNodes.at(node.src[2]).domain
            );
        }

        throw std::runtime_error("Unhandled op in inferDomain");
    }

    static float evalNode2D(const CompiledNode& node, int x, int z, std::vector<float>& scratch) {
        switch (node.op) {
        case Op::Constant:
            return node.value;

        case Op::Noise2D:
            return node.noise.GetNoise(static_cast<float>(x), static_cast<float>(z));

        case Op::Uniform2D:
            return DeterministicRandom::uniform2D(node.seed, x, z, node.low, node.high);

        case Op::Add:
            return scratch[node.src[0]] + scratch[node.src[1]];

        case Op::Mul:
            return scratch[node.src[0]] * scratch[node.src[1]];

        case Op::Invert:
            return -scratch[node.src[0]];

        case Op::Mix: {
            const float a = scratch[node.src[0]];
            const float b = scratch[node.src[1]];
            const float t = glm::clamp(scratch[node.src[2]], 0.0f, 1.0f);
            return glm::mix(a, b, t);
        }

        case Op::Noise3D:
        case Op::Uniform3D:
            break;
        }

        throw std::runtime_error("3D node reached evalNode2D");
    }

    static float evalNode3D(const CompiledNode& node, int x, int y, int z, std::vector<float>& scratch) {
        switch (node.op) {
        case Op::Noise3D:
            return node.noise.GetNoise(
                static_cast<float>(x),
                static_cast<float>(y),
                static_cast<float>(z)
            );

        case Op::Uniform3D:
            return DeterministicRandom::uniform3D(node.seed, x, y, z, node.low, node.high);

        case Op::Add:
            return scratch[node.src[0]] + scratch[node.src[1]];

        case Op::Mul:
            return scratch[node.src[0]] * scratch[node.src[1]];

        case Op::Invert:
            return -scratch[node.src[0]];

        case Op::Mix: {
            const float a = scratch[node.src[0]];
            const float b = scratch[node.src[1]];
            const float t = glm::clamp(scratch[node.src[2]], 0.0f, 1.0f);
            return glm::mix(a, b, t);
        }

        case Op::Constant:
        case Op::Noise2D:
        case Op::Uniform2D:
            break;
        }

        throw std::runtime_error("2D node reached evalNode3D");
    }

    void run2DPass(int x, int z, std::vector<float>& scratch) const {
        for (const CompiledNode& node : pass2D_) {
            scratch[node.dst] = evalNode2D(node, x, z, scratch);
        }
    }

    void run3DPass(int x, int y, int z, std::vector<float>& scratch) const {
        for (const CompiledNode& node : pass3D_) {
            scratch[node.dst] = evalNode3D(node, x, y, z, scratch);
        }
    }
};

class TerrainEvaluator {
public:
    explicit TerrainEvaluator(std::shared_ptr<const TerrainProgram> program)
        : program_(std::move(program)) {
        if (!program_) {
            throw std::runtime_error("TerrainEvaluator requires a valid TerrainProgram");
        }
        ctx_.ensureSize(program_->slotCount());
    }

    float evaluate(int x, int y, int z) {
        return program_->evaluate({x, y, z}, ctx_);
    }

    void invalidateColumnCache() {
        ctx_.invalidateColumn();
    }

private:
    std::shared_ptr<const TerrainProgram> program_;
    TerrainEvalContext ctx_;
};

int main() {
    const char* jsonText = R"json(
{
  "output": "final_density",
  "nodes": [
    { "id": "continentalness", "type": "noise2d", "seed": 1001, "frequency": 0.0015, "noise_type": "opensimplex2" },
    { "id": "erosion",         "type": "noise2d", "seed": 1002, "frequency": 0.0030, "noise_type": "perlin" },
    { "id": "base_mul",        "type": "mul", "inputs": ["continentalness", "erosion"] },

    { "id": "bias",            "type": "constant", "value": 0.15 },
    { "id": "base_add",        "type": "add", "inputs": ["base_mul", "bias"] },
    { "id": "base_inv",        "type": "invert", "inputs": ["base_add"] },

    { "id": "ridge",           "type": "noise2d", "seed": 1003, "frequency": 0.0060, "noise_type": "opensimplex2s" },
    { "id": "blend_raw",       "type": "noise2d", "seed": 1004, "frequency": 0.0020, "noise_type": "perlin" },
    { "id": "half",            "type": "constant", "value": 0.5 },
    { "id": "blend_half",      "type": "mul", "inputs": ["blend_raw", "half"] },
    { "id": "blend_t",         "type": "add", "inputs": ["blend_half", "half"] },

    { "id": "surface_2d",      "type": "mix", "inputs": ["base_inv", "ridge", "blend_t"] },

    { "id": "rand_jitter",     "type": "uniform2d", "seed": 777, "low": -0.05, "high": 0.05 },
    { "id": "surface_jittered","type": "add", "inputs": ["surface_2d", "rand_jitter"] },

    { "id": "caves_3d",        "type": "noise3d", "seed": 2001, "frequency": 0.0350, "noise_type": "opensimplex2" },
    { "id": "final_density",   "type": "add", "inputs": ["surface_jittered", "caves_3d"] }
  ]
}
)json";

    const json root = json::parse(jsonText);
    auto program = std::make_shared<const TerrainProgram>(TerrainProgram::fromJson(root));

    TerrainEvaluator evaluator(program);

    for (int x = 0; x < 2; ++x) {
        for (int z = 0; z < 2; ++z) {
            std::cout << "Column (" << x << ", " << z << ")\n";
            for (int y = 0; y < 6; ++y) {
                const float density = evaluator.evaluate(x, y, z);
                std::cout << "  y=" << y << " density=" << density << '\n';
            }
        }
    }

    return 0;
}
