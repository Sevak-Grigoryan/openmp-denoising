// experiments.hpp — experiments that each demonstrate one parallel programming concept
#pragma once
#include <string>

// name: race | false-sharing | schedule | tasks | weak | all
// Returns 0 on success, 2 for an unknown name.
int run_experiment(const std::string& name, unsigned long long seed, int reps, const std::string& out_dir);
