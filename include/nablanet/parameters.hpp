#pragma once

#include "mlp.hpp"

#include <array>
#include <concepts>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

namespace nablanet {

enum class ParameterKind { Weights, Biases, Other };
using ParameterShape = std::vector<std::size_t>;

struct ParameterSpec {
    std::string name;
    ParameterShape shape; // Row-major. An empty shape represents one scalar.
    ParameterKind kind{ParameterKind::Other};
    bool trainable{true};
    std::optional<std::size_t> layer{};
};

struct ParameterInfo : ParameterSpec {
    std::size_t offset;
    std::size_t size;
};

/// Owns descriptors in declaration order. No parameter storage is allocated.
class ParameterLayout {
public:
    explicit ParameterLayout(std::vector<ParameterSpec> specs);
    std::size_t size() const noexcept { return blocks_.size(); }
    std::size_t total_count() const noexcept { return count_; }
    std::size_t trainable_count() const noexcept;
    std::size_t frozen_count() const noexcept { return count_ - trainable_count(); }
    std::size_t index_of(std::string_view name) const;
    const ParameterInfo& operator[](std::size_t index) const { return blocks_.at(index); }
    const ParameterInfo& operator[](std::string_view name) const { return blocks_[index_of(name)]; }
    auto begin() const noexcept { return blocks_.begin(); }
    auto end() const noexcept { return blocks_.end(); }

    /// Storage compatibility is independent of the current trainability mask.
    bool compatible(const ParameterLayout& other) const noexcept;
    void require_compatible(const ParameterLayout& other) const;

private:
    template<class> friend class BasicParameters;
    std::vector<ParameterInfo> blocks_;
    std::size_t count_{};
};

template<class T> class BasicParameters;

/// Copies share the binding and metadata. Resolve vector storage on each access.
template<class T>
class BasicParameterView {
public:
    const ParameterInfo& info() const noexcept { return *info_; }
    const std::string& name() const noexcept { return info_->name; }
    const ParameterShape& shape() const noexcept { return info_->shape; }
    ParameterKind kind() const noexcept { return info_->kind; }
    bool trainable() const noexcept { return info_->trainable; }
    std::size_t size() const noexcept { return info_->size; }
    std::size_t offset() const noexcept { return info_->offset; }
    std::size_t rank() const noexcept { return shape().size(); }
    std::size_t dimension(std::size_t axis) const { return shape().at(axis); }
    std::span<T> values() const {
        if (!resolve_) return values_;
        auto block = resolve_(*info_);
        if (block.size() != size()) throw std::invalid_argument("Resized parameter: " + name());
        return block;
    }

    T& operator[](std::size_t i) const {
        if (i >= size()) throw std::out_of_range("Parameter index out of range.");
        return values()[i];
    }
    T& at(std::span<const std::size_t> indices) const {
        if (indices.size() != rank()) throw std::invalid_argument("Parameter index rank mismatch.");
        std::size_t i = 0;
        for (std::size_t axis = 0; axis < rank(); ++axis) {
            if (indices[axis] >= shape()[axis]) throw std::out_of_range("Parameter coordinate out of range.");
            i = i * shape()[axis] + indices[axis];
        }
        return values()[i];
    }
    template<std::integral... Index>
    T& operator()(Index... index) const {
        return at(std::array<std::size_t, sizeof...(Index)>{static_cast<std::size_t>(index)...});
    }

private:
    friend class BasicParameters<T>;
    friend struct LayerBindings;
    BasicParameterView(std::shared_ptr<const ParameterInfo> info, std::span<T> values)
        : info_(std::move(info)), values_(values) {}
    std::shared_ptr<const ParameterInfo> info_;
    std::span<T> values_;
    std::function<std::span<T>(const ParameterInfo&)> resolve_;
};

/// Bind either a contiguous vector or one disjoint span per parameter.
/// A bound vector or model must outlive the binding. Only explicit spans
/// require stable addresses. Use own() to transfer the storage lifetime.
/// Use BasicParameters<const double> for read-only access.
template<class T>
class BasicParameters {
public:
    using BufferType = std::conditional_t<std::is_const_v<T>, const Values, Values>;
    BasicParameters(ParameterLayout layout, BufferType& flat);
    static BasicParameters own(ParameterLayout layout, Values values);
    BasicParameters(ParameterLayout layout, std::span<T> flat);
    template<class Buffer> requires std::same_as<std::remove_cv_t<Buffer>, Values>
    BasicParameters(ParameterLayout, Buffer&&) = delete; // Never borrow a temporary vector.
    BasicParameters(ParameterLayout layout, std::vector<std::span<T>> blocks);
    const ParameterLayout& layout() const noexcept { return *layout_; }
    std::size_t size() const noexcept { return layout_->size(); }
    std::size_t total_count() const noexcept { return layout_->total_count(); }
    std::size_t trainable_count() const noexcept { return layout_->trainable_count(); }
    std::size_t frozen_count() const noexcept { return layout_->frozen_count(); }
    auto begin() const noexcept { return views_.begin(); }
    auto end() const noexcept { return views_.end(); }
    const BasicParameterView<T>& operator[](std::size_t index) const { return views_.at(index); }
    const BasicParameterView<T>& operator[](std::string_view name) const {
        return views_[layout_->index_of(name)];
    }

    void freeze(std::string_view name) requires (!std::is_const_v<T>) { freeze({name}); }
    void unfreeze(std::string_view name) requires (!std::is_const_v<T>) { unfreeze({name}); }
    void freeze(std::initializer_list<std::string_view> names) requires (!std::is_const_v<T>) {
        set_trainable(names, false);
    }
    void unfreeze(std::initializer_list<std::string_view> names) requires (!std::is_const_v<T>) {
        set_trainable(names, true);
    }

    Values flatten() const;
    void flatten_into(std::span<double> destination) const;
    void unflatten(std::span<const double> source) const requires (!std::is_const_v<T>);

    /// Bind independent buffers, sharing this view's layout and trainability.
    BasicParameters<double> bind(Values& flat) const { return {layout_, flat}; }
    BasicParameters<const double> bind(const Values& flat) const { return {layout_, flat}; }
    BasicParameters<const double> bind(const Values&&) const = delete;

private:
    template<class> friend class BasicParameters;
    friend struct LayerBindings;
    BasicParameters(std::shared_ptr<ParameterLayout> layout, BufferType& flat);
    BasicParameters(std::shared_ptr<ParameterLayout> layout, std::span<T> flat);
    friend class ParameterGroups;
    void set_trainable(std::initializer_list<std::string_view> names, bool enabled);
    void set_trainable(std::size_t index, bool enabled) { layout_->blocks_.at(index).trainable = enabled; }
    void append(std::span<T> block);
    std::shared_ptr<ParameterLayout> layout_;
    std::vector<BasicParameterView<T>> views_;
};

using ParameterView = BasicParameterView<double>;
using ConstParameterView = BasicParameterView<const double>;
using Parameters = BasicParameters<double>;
using ConstParameters = BasicParameters<const double>;
using ParameterGradients = Parameters;
using ParameterDirection = Parameters;
using ParameterTangent = Parameters;

ParameterLayout parameter_layout(const MLP& network);
Parameters parameters_of(MLP& network);
ConstParameters parameters_of(const MLP& network);
ConstParameters parameters_of(const MLP&&) = delete;
ParameterGradients parameters_of(const MLP& network, NetworkGradients& gradient);
ConstParameters parameters_of(const MLP& network, const NetworkGradients& gradient);
ConstParameters parameters_of(const MLP&, const NetworkGradients&&) = delete;

} // namespace nablanet
