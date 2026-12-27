// SPDX-License-Identifier: BSD-3-Clause
// Run the LIBLINEAR calls around training: model files, probabilities,
// weight access, cross-validation and parameter search. `random` is seeded
// with 1 before each call, as in a new process of the C commands.
#define main ref_driver_main
#include "ref_driver.cpp"
#undef main

#include <cstdint>
#include <cstring>

namespace {
std::string trace;
void capture(const char* text) { trace += text; }

void print_text(FILE* out, const std::string& text) {
    std::fputc('"', out);
    for (char c : text) {
        if (c == '\n') std::fputs("\\n", out);
        else if (c == '\t') std::fputs("\\t", out);
        else std::fputc(c, out);
    }
    std::fputc('"', out);
}

std::string read_text(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream text;
    text << input.rdbuf();
    return text.str();
}

void write_values(FILE* out, const std::vector<double>& values) {
    std::fputc('[', out);
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::fputc(',', out);
        print_double(out, values[i]);
    }
    std::fputc(']', out);
}

void search(FILE* out, const problem& prob, const parameter& param, double start_c, double start_p) {
    double best_c = -1, best_p = -1, score = -1;
    trace.clear();
    set_print_string_function(capture);
    std::srand(1);
    find_parameters(&prob, &param, 5, start_c, start_p, &best_c, &best_p, &score);
    set_print_string_function(quiet);
    std::fprintf(out, "{\"start_C\":");
    print_double(out, start_c);
    std::fprintf(out, ",\"start_p\":");
    print_double(out, start_p);
    std::fprintf(out, ",\"C\":");
    print_double(out, best_c);
    std::fprintf(out, ",\"p\":");
    print_double(out, best_p);
    std::fprintf(out, ",\"score\":");
    print_double(out, score);
    std::fprintf(out, ",\"trace\":");
    print_text(out, trace);
    std::fputc('}', out);
}

void run(FILE* out, Case& c, int solver, const std::string& scratch) {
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
    model* fitted = train(&prob, &c.param);
    require(save_model(scratch.c_str(), fitted) == 0, "Cannot save the model.");
    const int k = get_nr_class(fitted);
    std::fprintf(out, "{\"solver\":%d,\"model\":", solver);
    print_text(out, read_text(scratch));
    std::fprintf(out, ",\"probabilities\":");
    if (!check_probability_model(fitted)) std::fprintf(out, "null");
    else {
        std::vector<double> all;
        std::vector<double> one(k < 2 ? 2 : k);
        for (auto* row : x) {
            predict_probability(fitted, row, one.data());
            all.insert(all.end(), one.begin(), one.begin() + k);
        }
        write_values(out, all);
    }
    std::vector<double> coefficients, intercepts;
    for (int j = 0; j <= c.features + 1; ++j)
        for (int i = 0; i < k; ++i) coefficients.push_back(get_decfun_coef(fitted, j, i));
    if (solver != ONECLASS_SVM)
        for (int i = 0; i < k; ++i) intercepts.push_back(get_decfun_bias(fitted, i));
    std::fprintf(out, ",\"coefficients\":");
    write_values(out, coefficients);
    std::fprintf(out, ",\"intercepts\":");
    write_values(out, intercepts);
    std::fprintf(out, ",\"cross_validation\":[");
    const int folds[] = {2, 5, prob.l + 3};
    for (int i = 0; i < 3; ++i) {
        std::vector<double> target(prob.l);
        std::srand(1);
        cross_validation(&prob, &c.param, folds[i], target.data());
        std::fprintf(out, "%s{\"folds\":%d,\"targets\":", i ? "," : "", folds[i]);
        write_values(out, target);
        std::fputc('}', out);
    }
    std::fprintf(out, "],\"search\":[");
    if (solver == L2R_LR || solver == L2R_L2LOSS_SVC) {
        search(out, prob, c.param, -1, -1);
        std::fputc(',', out);
        search(out, prob, c.param, 100, -1);
    } else if (solver == L2R_L2LOSS_SVR) {
        search(out, prob, c.param, -1, -1);
        // With zero targets only, a given p divides by zero before a cast to int.
        // That is undefined in C, so it is not a reference result.
        bool zero = true;
        for (double y : c.labels) zero = zero && y == 0;
        if (!zero) {
            std::fputc(',', out);
            search(out, prob, c.param, 0.5, 0.3);
        }
    }
    std::fprintf(out, "]}");
    free_and_destroy_model(&fitted);
}

// Random bit patterns, integers that end in zeros, and halfway cases.
void number_table(FILE* out) {
    uint64_t state = 0x9E3779B97F4A7C15u;
    const auto next = [&state] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    std::vector<double> values = {0.0, -0.0, 1.0, -1.0, 10.0, 1e5, 1e6, 1e7, 12345680.0, 1e16,
        1e17, 1e18, 123456.5, 1234565.0, 0.5, 2.5, 1e-4, 1e-5, 9.99999e5, 999999.5, 0.0001234565,
        2251799813685249.25, 2251799813685249.75, 1125899906842624.125, 4.9406564584124654e-324,
        2.2250738585072014e-308, 1.7976931348623157e308};
    while (values.size() < 1000) {
        double value;
        const uint64_t bits = next();
        std::memcpy(&value, &bits, sizeof value);
        if (std::isfinite(value)) values.push_back(value);
    }
    while (values.size() < 1500) values.push_back(double(next() % 1000000) * std::pow(10, double(next() % 18)));
    while (values.size() < 2000) values.push_back(double(next() >> 11) / double(1u << (next() % 12)));
    while (values.size() < 2500) values.push_back(double(next() % 20000001) / 1e7 - 1);
    std::fprintf(out, "[");
    for (size_t i = 0; i < values.size(); ++i) {
        uint64_t bits;
        std::memcpy(&bits, &values[i], sizeof bits);
        std::fprintf(out, "%s[\"%016llx\",\"%.17g\",\"%g\"]", i ? ",\n" : "",
                     static_cast<unsigned long long>(bits), values[i], values[i]);
    }
    std::fprintf(out, "]\n");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "Use: interface_driver CASE.txt|numbers OUTPUT.json");
        std::setlocale(LC_ALL, "C");
        set_print_string_function(quiet);
        FILE* out = std::fopen(argv[2], "wb");
        require(out != nullptr, "Cannot open the output file.");
        if (std::strcmp(argv[1], "numbers") == 0) number_table(out);
        else {
            Case c = read_case(argv[1]);
            std::fprintf(out, "{\"runs\":[");
            for (size_t i = 0; i < c.solvers.size(); ++i) {
                if (i) std::fprintf(out, ",\n");
                run(out, c, c.solvers[i], std::string(argv[2]) + ".model");
            }
            std::fprintf(out, "]}\n");
        }
        require(std::fclose(out) == 0, "Cannot write the output file.");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
