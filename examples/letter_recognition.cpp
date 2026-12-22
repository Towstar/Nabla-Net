#include <nablanet/nablanet.hpp>
#include "standardize.hpp"

#include <algorithm>
#include <iostream>

using namespace nablanet;

int main() {
    auto letters = load_letter_recognition();
    const auto split = letters.source_split->test_begin;
    const auto classes = letters.class_names.size();
    Dataset training(letters.samples.begin(), letters.samples.begin()+split);
    examples::Standardizer inputs(training, &Sample::input);
    for (auto& row : training) inputs.transform(row.input);
    one_hot_targets(training, classes);

    auto model = make_mlp({16, 64, 64, classes}, 42);
    model.layer_activations = {Activations::Tanh, Activations::Tanh, Activations::Linear};
    TrainingConfig config{.batch_mode = BatchMode::MiniBatch, .batch_size = 128,
                          .max_epochs = 3, .shuffle = true, .shuffle_seed = 42};
    train(model, training, make_adam(), config, make_objective_config(make_softmax_cross_entropy_objective()));

    std::size_t correct = 0;
    std::vector<std::size_t> hits(classes), counts(classes);
    for (std::size_t i = split; i < letters.samples.size(); ++i) {
        auto& row = letters.samples[i];
        inputs.transform(row.input);
        const auto cache = forward_pass(model, row.input);
        const auto& logits = cache.pre_activations.back();
        const auto predicted = static_cast<std::size_t>(std::max_element(logits.begin(), logits.end())-logits.begin());
        const auto actual = static_cast<std::size_t>(row.target[0]);
        ++counts[actual];
        if (actual == predicted) {
            ++correct;
            ++hits[actual];
        }
    }
    std::cout << "Test accuracy " << 100.0*correct/(letters.samples.size()-split) << "%\n";
    for (std::size_t i = 0; i < classes; ++i)
        std::cout << letters.class_names[i] << " correct " << hits[i] << '/' << counts[i] << '\n';
}
