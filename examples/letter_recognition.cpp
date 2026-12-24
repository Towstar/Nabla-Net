#include <nablanet/nablanet.hpp>
#include "standardize.hpp"

#include <iostream>

using namespace nablanet;

int main() {
    auto letters = load_letter_recognition();
    const auto split = letters.source_split->test_begin;
    const auto classes = letters.class_names.size();
    Dataset training(letters.samples.begin(), letters.samples.begin()+split);
    Dataset test(letters.samples.begin()+split, letters.samples.end());
    examples::Standardizer inputs(training, &Sample::input);
    for (auto& row : training) inputs.transform(row.input);
    for (auto& row : test) inputs.transform(row.input);
    one_hot_targets(training, classes);

    auto model = make_mlp({16, 64, 64, classes}, 42);
    model.layer_activations = {Activations::Tanh, Activations::Tanh, Activations::Linear};
    TrainingConfig config{.batch_mode = BatchMode::MiniBatch, .batch_size = 128,
                          .max_epochs = 3, .shuffle = true, .shuffle_seed = 42};
    config.on_epoch_end = epoch_logger(std::cout);
    auto problem = make_problem(model, training, make_objective_config(make_softmax_cross_entropy_objective()));
    train(problem, make_adam(), config);

    // Classification accepts the original integer labels on held-out rows.
    auto evaluation = Metrics::MulticlassClassification;
    evaluation.metrics.push_back(Metrics::ConfusionMatrix);
    const auto report = evaluate(problem, test, evaluation);
    report.print("Test");
    for (std::size_t i = 0; i < classes; ++i) {
        const auto& counts = report.confusion_matrix[i];
        std::size_t total = 0;
        for (auto n : counts) total += n;
        std::cout << letters.class_names[i] << " correct " << counts[i] << '/' << total << '\n';
    }
}
