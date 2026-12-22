/*
    MLP EVAL

    Example of evaluating in C++ an MLP trained and exported with pyLOM.
    It loads the AOTInductor package and the scalers written by
    example_MLP_export_xfoil.py, evaluates the reference points and compares
    the result with the prediction of Python.

    Steps (from the folder that holds DATA):
        1. Train and export the model in Python:
            > python Examples/NN/export_cpp/example_MLP_export_xfoil.py
        2. Download libtorch, with the same version as the torch used in step 1:
            > Examples/NN/export_cpp/install_libtorch.sh
        3. Build (libtorch 2.15 needs a C++20 compiler):
            > cmake -S Examples/NN/export_cpp -B build_cpp -DCMAKE_PREFIX_PATH=$PWD/libtorch
            > cmake --build build_cpp
        4. Run, passing the results folder of step 1:
            > ./build_cpp/MLP_Eval out/MLP_export_xfoil

    The package runs on the device the model was exported on (CPU in this example).
    For CUDA, export the model on the GPU, download the CUDA libtorch and move the
    input tensor to torch::kCUDA before running the model.

    Authors: Arnau Miro
    Last rev: 22/12/2026
*/
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include "MinMaxScaler.hpp"

#define CRASH(...) {fprintf(stderr,__VA_ARGS__); exit(1);}

typedef float real; // Precision of the exported model (float32 by default in pyLOM)
typedef std::vector<std::vector<real>> Matrix; // (n_samples,n_features)


// Read the reference file: one point per row, inputs first and the Python output in the last column
static void read_reference(const std::string &fname,Matrix &X,Matrix &Y) {
    std::ifstream f(fname);
    // The file is written by the Python script, check that it is there
    if (!f) CRASH("Reference file <%s> not found\n",fname.c_str());

    std::string line;
    while (std::getline(f,line)) {
        if (line.empty() || line[0] == '#') continue; // skip the header
        std::istringstream ss(line);
        std::vector<real> row;
        real v;
        while (ss >> v) row.push_back(v);
        Y.push_back({row.back()});
        row.pop_back();
        X.push_back(row);
    }
}

// Copy a matrix into a (rows,cols) tensor
static torch::Tensor to_tensor(const Matrix &X) {
    const int64_t n = X.size(), m = X[0].size();
    torch::Tensor t = torch::empty({n,m},c10::CppTypeToScalarType<real>::value);
    auto a = t.accessor<real,2>();
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < m; ++j)
            a[i][j] = X[i][j];
    return t;
}

// Copy a (rows,cols) tensor into a matrix
static Matrix to_matrix(const torch::Tensor &t) {
    torch::Tensor tc = t.to(torch::kCPU).contiguous();
    auto a = tc.accessor<real,2>();
    Matrix X(tc.size(0),std::vector<real>(tc.size(1)));
    for (size_t i = 0; i < X.size(); ++i)
        for (size_t j = 0; j < X[i].size(); ++j)
            X[i][j] = a[i][j];
    return X;
}


int main(int argc,char **argv) {
    const std::string resudir = (argc > 1) ? argv[1] : "out/MLP_export_xfoil";
    c10::InferenceMode mode; // No autograd during inference

    // Load the exported model and the scalers saved by pyLOM
    torch::inductor::AOTIModelPackageLoader model(resudir + "/model.pt2");
    MinMaxScaler<real> inputs_scaler  = MinMaxScaler<real>::load(resudir + "/inputs_scaler.json");
    MinMaxScaler<real> outputs_scaler = MinMaxScaler<real>::load(resudir + "/outputs_scaler.json");

    // Reference points: inputs (x,y,Re,AoA) and cp predicted in Python
    Matrix X, Ypy;
    read_reference(resudir + "/reference.txt",X,Ypy);

    // Scale the inputs, evaluate the model and undo the scaling of the outputs
    torch::Tensor x = to_tensor(inputs_scaler.transform(X));
    torch::Tensor y = model.run({x})[0];
    Matrix Y        = outputs_scaler.inverse_transform(to_matrix(y));

    // Compare with Python
    real maxerr = 0.;
    printf("%14s %14s %14s %14s %14s %14s\n","x","y","Re","AoA","cp C++","cp Python");
    for (size_t i = 0; i < X.size(); ++i) {
        printf("%14.6e %14.6e %14.6e %14.6e %14.6e %14.6e\n",X[i][0],X[i][1],X[i][2],X[i][3],Y[i][0],Ypy[i][0]);
        maxerr = std::max(maxerr,std::abs(Y[i][0] - Ypy[i][0]));
    }
    printf("Max abs difference C++ vs Python: %e\n",maxerr);
    return 0;
}
