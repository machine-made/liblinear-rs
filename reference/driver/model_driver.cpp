// SPDX-License-Identifier: BSD-3-Clause
// Train on one case and save one LIBLINEAR model file for each of its solvers.
// Each file is also loaded with the C reader. The loaded model must give the
// same decision values by bits and the same file when it is saved again.
// A file CASE.init beside CASE.txt holds the start weights, one on each line.
#define main ref_driver_main
#include "ref_driver.cpp"
#undef main

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <set>

namespace {
using Owned = std::unique_ptr<model, void (*)(model*)>;

Owned own(model* fitted) {
    require(fitted != nullptr, "The model is empty.");
    return Owned(fitted, [](model* m) { free_and_destroy_model(&m); });
}

std::string read_text(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "Cannot open the model file.");
    std::ostringstream text;
    text << input.rdbuf();
    return text.str();
}

std::vector<double> read_start_weights(std::string path) {
    path.replace(path.size() - 4, 4, ".init");
    std::ifstream input(path);
    std::vector<double> weights;
    std::string word;
    while (input >> word) {
        char* end = nullptr;
        errno = 0;
        weights.push_back(std::strtod(word.c_str(), &end));
        require(end == word.c_str() + word.size() && errno == 0 && std::isfinite(weights.back()),
                "The start weights are not valid.");
    }
    require(!input.is_open() || !weights.empty(), "The file of start weights is empty.");
    return weights;
}

// C train reads one start weight for each model weight and does not check the
// count. Only solvers 0, 2 and 11 take them.
size_t start_weight_count(const Case& c, int solver) {
    const size_t rows = c.features + (c.bias >= 0 ? 1 : 0);
    // The targets of a regression need not fit into an int.
    if (solver != L2R_LR && solver != L2R_L2LOSS_SVC) return rows;
    const size_t classes = std::set<int>(c.labels.begin(), c.labels.end()).size();
    return classes == 2 ? rows : rows * classes;
}

void save_run(Case& c, int solver, const std::string& path) {
    std::vector<feature_node*> x;
    for (auto& row : c.rows) x.push_back(row.data());
    problem prob{};
    prob.l = int(x.size());
    prob.n = c.features + (c.bias >= 0 ? 1 : 0);
    prob.y = c.labels.data();
    prob.x = x.data();
    prob.bias = c.bias;
    c.param.solver_type = solver;
    c.param.nr_weight = int(c.class_weights.size());
    c.param.weight_label = c.weight_labels.data();
    c.param.weight = c.class_weights.data();
    const char* error = check_parameter(&prob, &c.param);
    if (error) throw std::runtime_error(error);
    std::srand(1);
    const Owned fitted = own(train(&prob, &c.param));
    require(save_model(path.c_str(), fitted.get()) == 0, "Cannot save the model.");

    const Owned loaded = own(load_model(path.c_str()));
    const std::string again = path + ".again";
    require(save_model(again.c_str(), loaded.get()) == 0, "Cannot save the loaded model.");
    const bool same = read_text(path) == read_text(again);
    require(std::remove(again.c_str()) == 0, "Cannot remove the second model file.");
    require(same, "The second model file differs.");
    const int columns = fitted->nr_class == 2 && solver != MCSVM_CS ? 1 : fitted->nr_class;
    std::vector<double> left(columns), right(columns);
    for (auto* row : x) {
        predict_values(fitted.get(), row, left.data());
        predict_values(loaded.get(), row, right.data());
        require(std::memcmp(left.data(), right.data(), sizeof(double) * columns) == 0,
                "The loaded model gives another decision value.");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "Use: model_driver CASE.txt OUTPUT_PREFIX");
        std::setlocale(LC_ALL, "C");
        set_print_string_function(quiet);
        Case c = read_case(argv[1]);
        std::vector<double> start = read_start_weights(argv[1]);
        c.param.init_sol = start.empty() ? nullptr : start.data();
        for (int solver : c.solvers) {
            require(start.empty() || start.size() == start_weight_count(c, solver),
                    "The number of start weights is wrong.");
            save_run(c, solver, std::string(argv[2]) + ".solver" + std::to_string(solver) + ".model");
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
