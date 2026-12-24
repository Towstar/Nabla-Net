#include <nablanet/parameters.hpp>
#include "detail/validation.hpp"

#include <algorithm>
#include <limits>
#include <set>

namespace nablanet {

ParameterLayout::ParameterLayout(std::vector<ParameterSpec> specs) {
    detail::require_nonempty(specs.size(), "Parameter layout");
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    std::set<std::string_view> names;
    blocks_.reserve(specs.size());
    for (auto& spec : specs) {
        if (spec.name.find_first_not_of(" \t\n\r") == std::string::npos)
            throw std::invalid_argument("Parameter names cannot be blank.");
        if (spec.kind != ParameterKind::Weights && spec.kind != ParameterKind::Biases &&
            spec.kind != ParameterKind::Other)
            throw std::invalid_argument("Invalid parameter kind.");
        std::size_t size = 1;
        for (auto dimension : spec.shape) {
            detail::require_positive_count(dimension, "Parameter dimension");
            if (size > max / dimension) throw std::overflow_error("Parameter size overflow.");
            size *= dimension;
        }
        if (size > max - count_) throw std::overflow_error("Parameter count overflow.");
        blocks_.push_back({std::move(spec), count_, size});
        if (!names.insert(blocks_.back().name).second)
            throw std::invalid_argument("Duplicate parameter name: " + blocks_.back().name);
        count_ += size;
    }
}

std::size_t ParameterLayout::trainable_count() const noexcept {
    std::size_t total = 0;
    for (const auto& block : blocks_)
        if (block.trainable) total += block.size;
    return total;
}

std::size_t ParameterLayout::index_of(std::string_view name) const {
    for (std::size_t i = 0; i < size(); ++i)
        if (blocks_[i].name == name) return i;
    throw std::invalid_argument("Unknown parameter: " + std::string(name));
}

bool ParameterLayout::compatible(const ParameterLayout& other) const noexcept {
    if (this == &other) return true;
    if (size() != other.size()) return false;
    for (std::size_t i = 0; i < size(); ++i) {
        const auto& a = blocks_[i];
        const auto& b = other.blocks_[i];
        if (a.name != b.name || a.shape != b.shape || a.kind != b.kind || a.layer != b.layer)
            return false;
    }
    return true;
}

void ParameterLayout::require_compatible(const ParameterLayout& other) const {
    if (!compatible(other)) throw std::invalid_argument("Incompatible parameter layouts.");
}

namespace {
bool overlaps(std::span<const double> a, std::span<const double> b) {
    std::less<const double*> less;
    return less(a.data(), b.data() + b.size()) && less(b.data(), a.data() + a.size());
}
} // namespace

template<class T>
void BasicParameters<T>::append(std::span<T> block) {
    const auto& info = (*layout_)[views_.size()];
    detail::require_size(block.size(), info.size, info.name);
    views_.push_back(BasicParameterView<T>({layout_, &info}, block));
}

template<class T>
BasicParameters<T>::BasicParameters(ParameterLayout layout, std::vector<std::span<T>> blocks)
    : layout_(std::make_shared<ParameterLayout>(std::move(layout))) {
    detail::require_size(blocks.size(), size(), "Parameter blocks");
    views_.reserve(size());
    for (auto block : blocks) append(block);
    std::sort(blocks.begin(), blocks.end(), [](auto a, auto b) {
        return std::less<const double*>{}(a.data(), b.data());
    });
    for (std::size_t i = 1; i < blocks.size(); ++i)
        if (overlaps(blocks[i - 1], blocks[i]))
            throw std::invalid_argument("Parameter blocks must be disjoint.");
}

template<class T>
BasicParameters<T>::BasicParameters(std::shared_ptr<ParameterLayout> layout, std::span<T> flat)
    : layout_(std::move(layout)) {
    detail::require_size(flat.size(), total_count(), "Flat parameters");
    views_.reserve(size());
    for (const auto& info : *layout_) append(flat.subspan(info.offset, info.size));
}

template<class T>
BasicParameters<T>::BasicParameters(ParameterLayout layout, std::span<T> flat)
    : BasicParameters(std::make_shared<ParameterLayout>(std::move(layout)), flat) {}

template<class T>
BasicParameters<T>::BasicParameters(std::shared_ptr<ParameterLayout> layout, BufferType& flat)
    : BasicParameters(std::move(layout), std::span<T>(flat)) {
    for (auto& view : views_) {
        view.resolve_ = [&flat, count = total_count()](const ParameterInfo& info) {
            detail::require_size(flat.size(), count, "Flat parameters");
            return std::span<T>(flat).subspan(info.offset, info.size);
        };
    }
}

template<class T>
BasicParameters<T>::BasicParameters(ParameterLayout layout, BufferType& flat)
    : BasicParameters(std::make_shared<ParameterLayout>(std::move(layout)), flat) {}

template<class T>
BasicParameters<T> BasicParameters<T>::own(ParameterLayout layout, Values values) {
    // Aliasing ownership keeps the fixed-size storage alive in copied views.
    struct Storage { ParameterLayout layout; Values values; };
    auto storage = std::make_shared<Storage>(Storage{std::move(layout), std::move(values)});
    return BasicParameters({storage, &storage->layout}, std::span<T>(storage->values));
}

template<class T>
Values BasicParameters<T>::flatten() const {
    Values result(total_count());
    flatten_into(result);
    return result;
}

template<class T>
void BasicParameters<T>::flatten_into(std::span<double> destination) const {
    detail::require_size(destination.size(), total_count(), "Flatten destination");
    for (const auto& block : views_) {
        if (overlaps(destination, block.values()) &&
            destination.data() + block.offset() != block.values().data())
            throw std::invalid_argument("Flatten destination partially aliases parameters.");
    }
    for (const auto& block : views_) {
        auto* out = destination.data() + block.offset();
        if (out != block.values().data()) std::copy_n(block.values().data(), block.size(), out);
    }
}

template<class T>
void BasicParameters<T>::unflatten(std::span<const double> source) const requires (!std::is_const_v<T>) {
    detail::require_vector(source, total_count(), "Flat parameters");
    for (const auto& block : views_) {
        if (overlaps(source, block.values()) && source.data() + block.offset() != block.values().data())
            throw std::invalid_argument("Flat source partially aliases parameters.");
    }
    for (const auto& block : views_) {
        const auto* in = source.data() + block.offset();
        if (in != block.values().data()) std::copy_n(in, block.size(), block.values().data());
    }
}

template<class T>
void BasicParameters<T>::set_trainable(std::initializer_list<std::string_view> names, bool enabled) {
    detail::require_nonempty(names.size(), "Parameter selection");
    std::set<std::size_t> selected;
    for (const auto name : names)
        if (!selected.insert(layout_->index_of(name)).second)
            throw std::invalid_argument("Repeated parameter in selection.");
    for (const auto index : selected) set_trainable(index, enabled);
}

template class BasicParameters<double>;
template class BasicParameters<const double>;

ParameterLayout parameter_layout(const MLP& network) {
    validate_network(network);
    std::vector<ParameterSpec> specs;
    specs.reserve(2 * network.layers.size());
    for (std::size_t i = 0; i < network.layers.size(); ++i) {
        const auto& layer = network.layers[i];
        const std::string prefix = "layers." + std::to_string(i);
        specs.push_back({prefix + ".weights", {layer.output_size, layer.input_size},
                         ParameterKind::Weights, true, i});
        specs.push_back({prefix + ".biases", {layer.output_size}, ParameterKind::Biases, true, i});
    }
    return ParameterLayout(std::move(specs));
}

struct LayerBindings {
    template<class T, class Storage>
    static BasicParameters<T> bind(const MLP& network, Storage& storage) {
        std::vector<std::span<T>> blocks;
        blocks.reserve(2 * storage.layers.size());
        for (auto& layer : storage.layers) {
            blocks.emplace_back(layer.weights);
            blocks.emplace_back(layer.biases);
        }
        BasicParameters<T> result(parameter_layout(network), std::move(blocks));
        for (auto& view : result.views_) {
            view.resolve_ = [&storage, count = storage.layers.size()](const ParameterInfo& info) {
                detail::require_size(storage.layers.size(), count, "Layer count");
                auto& layer = storage.layers[*info.layer];
                if constexpr (std::is_same_v<std::remove_const_t<Storage>, MLP>) {
                    detail::require_size(layer.output_size, info.shape[0], info.name);
                    if (info.kind == ParameterKind::Weights)
                        detail::require_size(layer.input_size, info.shape[1], info.name);
                }
                return std::span<T>(info.kind == ParameterKind::Weights ? layer.weights : layer.biases);
            };
        }
        return result;
    }
};

Parameters parameters_of(MLP& network) { return LayerBindings::bind<double>(network, network); }
ConstParameters parameters_of(const MLP& network) { return LayerBindings::bind<const double>(network, network); }
ParameterGradients parameters_of(const MLP& network, NetworkGradients& gradient) {
    return LayerBindings::bind<double>(network, gradient);
}
ConstParameters parameters_of(const MLP& network, const NetworkGradients& gradient) {
    return LayerBindings::bind<const double>(network, gradient);
}

} // namespace nablanet
