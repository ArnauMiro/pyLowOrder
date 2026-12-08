/*
    MINMAXSCALER

    C++17 translation of the pyLOM.NN.MinMaxScaler class, templated on the
    scalar type T (float, double, long double, ...). It reads and writes the
    same JSON files as the Python class.

    Authors: Arnau Miro
    Last rev: 08/12/2026
*/
// Notes on the mapping from Python:
//   * np.ndarray / torch.Tensor (2D, shape (n_samples, n_features))
//         -> Matrix = std::vector<std::vector<T>>   (row-major)
//   * A 1D input in Python was promoted to a column vector; here a helper
//     ensure_2d() does the same for std::vector<T>.
//   * blocks=[slice(0,1), slice(1,3)] or [[0],[1,2]]
//         -> Blocks = std::vector<std::vector<std::size_t>>  (index lists).
//       A helper MinMaxScaler<T>::slice(start, stop) builds an index list
//       from a half-open range, mirroring Python's slice(start, stop).
//   * The list-of-variables API is preserved through overloads taking
//     std::vector<Matrix>.
//   * save()/load() write/read the same JSON layout the Python version uses
//     ("feature_range", "variable_scaling_params", "column", "blocks"),
//     so files are interchangeable between the two implementations.
//     Numbers are always serialized/parsed as double, matching Python's
//     float(block.min()) / float(block.max()) — so a scaler saved with
//     one precision can be loaded as another instantiation.
//
// No external dependencies (JSON is hand-serialized/parsed for this schema).

#ifndef MINMAXSCALER_HPP
#define MINMAXSCALER_HPP

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

template <typename T = double>
class MinMaxScaler {
    static_assert(std::is_floating_point_v<T>,
                  "MinMaxScaler requires a floating-point scalar type "
                  "(scaling integer data in place would truncate results)");

public:
    using value_type = T;
    using Matrix = std::vector<std::vector<T>>;           // (n_samples, n_features)
    using Blocks = std::vector<std::vector<std::size_t>>; // column groupings

    struct MinMax {
        T min;
        T max;
    };

    explicit MinMaxScaler(std::pair<T, T> feature_range = {T(0), T(1)},
                          bool column = false,
                          Blocks blocks = {})
        : feature_range_(std::move(feature_range)),
          column_(column),
          blocks_(std::move(blocks)),
          is_fitted_(false),
          fit_from_list_(false) {}

    bool is_fitted() const { return is_fitted_; }

    const std::vector<MinMax>& variable_scaling_params() const {
        return scaling_params_;
    }

    // Equivalent of Python's slice(start, stop): half-open column range.
    static std::vector<std::size_t> slice(std::size_t start, std::size_t stop) {
        std::vector<std::size_t> idx;
        idx.reserve(stop > start ? stop - start : 0);
        for (std::size_t i = start; i < stop; ++i) idx.push_back(i);
        return idx;
    }

    // Promote a 1D vector to a single-column matrix (Python _ensure_2d).
    static Matrix ensure_2d(const std::vector<T>& x) {
        Matrix out(x.size(), std::vector<T>(1));
        for (std::size_t i = 0; i < x.size(); ++i) out[i][0] = x[i];
        return out;
    }

    // ------------------------------ fit ------------------------------

    // Single-matrix input: split into blocks (per-column when no blocks given).
    void fit(const Matrix& X) {
        check_rectangular(X);
        const auto blocks = split_into_blocks(X);
        fit_blocks(blocks);
        fit_from_list_ = false;
    }

    // List input: each element is an independent variable (may be multi-column).
    void fit(const std::vector<Matrix>& variables) {
        for (const auto& v : variables) check_rectangular(v);
        fit_blocks(variables);
        fit_from_list_ = true;
    }

    void fit(const std::vector<T>& x) { fit(ensure_2d(x)); }

    // ---------------------------- transform ---------------------------

    Matrix transform(const Matrix& X) const {
        require_fitted("transform");
        check_rectangular(X);
        auto blocks = split_into_blocks(X);
        if (blocks.size() != scaling_params_.size()) {
            throw std::runtime_error(
                "Number of variables to transform (" + std::to_string(blocks.size()) +
                ") does not match the number fitted (" +
                std::to_string(scaling_params_.size()) + ")");
        }
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            scale_block_inplace(blocks[i], scaling_params_[i]);
        }
        Matrix out = stack_blocks(blocks);
        return column_ ? transpose(out) : out;
    }

    std::vector<Matrix> transform(const std::vector<Matrix>& variables) const {
        require_fitted("transform");
        if (variables.size() != scaling_params_.size()) {
            throw std::runtime_error(
                "Number of variables to transform (" + std::to_string(variables.size()) +
                ") does not match the number fitted (" +
                std::to_string(scaling_params_.size()) + ")");
        }
        std::vector<Matrix> out;
        out.reserve(variables.size());
        for (std::size_t i = 0; i < variables.size(); ++i) {
            Matrix v = variables[i];
            check_rectangular(v);
            scale_block_inplace(v, scaling_params_[i]);
            out.push_back(std::move(v));
        }
        return out;
    }

    Matrix fit_transform(const Matrix& X) {
        fit(X);
        return transform(X);
    }

    std::vector<Matrix> fit_transform(const std::vector<Matrix>& variables) {
        fit(variables);
        return transform(variables);
    }

    // ------------------------ inverse_transform -----------------------

    Matrix inverse_transform(const Matrix& X) const {
        require_fitted("inverse_transform");
        // If transform() transposed the output, undo that first.
        Matrix Xw = column_ ? transpose(X) : X;
        check_rectangular(Xw);
        auto blocks = split_into_blocks(Xw);
        if (blocks.size() != scaling_params_.size()) {
            throw std::runtime_error(
                "Number of variables to inverse transform (" +
                std::to_string(blocks.size()) + ") does not match the number fitted (" +
                std::to_string(scaling_params_.size()) + ")");
        }
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            inverse_block_inplace(blocks[i], scaling_params_[i]);
        }
        return stack_blocks(blocks);
    }

    std::vector<Matrix> inverse_transform(const std::vector<Matrix>& variables) const {
        require_fitted("inverse_transform");
        if (variables.size() != scaling_params_.size()) {
            throw std::runtime_error(
                "Number of variables to inverse transform (" +
                std::to_string(variables.size()) + ") does not match the number fitted (" +
                std::to_string(scaling_params_.size()) + ")");
        }
        std::vector<Matrix> out;
        out.reserve(variables.size());
        for (std::size_t i = 0; i < variables.size(); ++i) {
            Matrix v = variables[i];
            check_rectangular(v);
            inverse_block_inplace(v, scaling_params_[i]);
            out.push_back(std::move(v));
        }
        return out;
    }

    // ---------------------------- save/load ---------------------------

    void save(const std::string& filepath) const {
        require_fitted("save");
        std::ofstream f(filepath);
        if (!f) throw std::runtime_error("Could not open file for writing: " + filepath);

        f << "{\n";
        f << "    \"feature_range\": ["
          << json_num(static_cast<double>(feature_range_.first)) << ", "
          << json_num(static_cast<double>(feature_range_.second)) << "],\n";
        f << "    \"variable_scaling_params\": [\n";
        for (std::size_t i = 0; i < scaling_params_.size(); ++i) {
            f << "        {\"min\": " << json_num(static_cast<double>(scaling_params_[i].min))
              << ", \"max\": " << json_num(static_cast<double>(scaling_params_[i].max)) << "}";
            f << (i + 1 < scaling_params_.size() ? ",\n" : "\n");
        }
        f << "    ],\n";
        f << "    \"column\": " << (column_ ? "true" : "false") << ",\n";
        f << "    \"blocks\": ";
        if (blocks_.empty()) {
            f << "null";
        } else {
            f << "[";
            for (std::size_t b = 0; b < blocks_.size(); ++b) {
                f << "[";
                for (std::size_t j = 0; j < blocks_[b].size(); ++j) {
                    f << blocks_[b][j];
                    if (j + 1 < blocks_[b].size()) f << ", ";
                }
                f << "]";
                if (b + 1 < blocks_.size()) f << ", ";
            }
            f << "]";
        }
        f << "\n}\n";
    }

    static MinMaxScaler load(const std::string& filepath) {
        std::ifstream f(filepath);
        if (!f) throw std::runtime_error("No file found at " + filepath);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();

        MinMaxScaler scaler;
        const auto fr = parse_feature_range(text);
        scaler.feature_range_ = {static_cast<T>(fr.first), static_cast<T>(fr.second)};
        scaler.column_        = parse_bool_field(text, "column");
        scaler.blocks_        = parse_blocks(text);
        scaler.scaling_params_ = parse_scaling_params(text);
        scaler.is_fitted_ = true;
        return scaler;
    }

private:
    std::pair<T, T> feature_range_;
    bool column_;
    Blocks blocks_;
    bool is_fitted_;
    bool fit_from_list_;
    std::vector<MinMax> scaling_params_;

    // --------------------------- helpers ---------------------------

    void require_fitted(const std::string& op) const {
        if (!is_fitted_) {
            throw std::runtime_error("Scaler must be fitted before " + op);
        }
    }

    static void check_rectangular(const Matrix& X) {
        if (X.empty()) throw std::invalid_argument("Input matrix is empty");
        const std::size_t ncols = X.front().size();
        for (const auto& row : X) {
            if (row.size() != ncols) {
                throw std::invalid_argument("Input matrix rows have inconsistent lengths");
            }
        }
    }

    // Split X (n_samples, n_features) into blocks of columns.
    std::vector<Matrix> split_into_blocks(const Matrix& X) const {
        const std::size_t nrows = X.size();
        const std::size_t ncols = X.front().size();

        Blocks effective;
        if (blocks_.empty()) {
            effective.reserve(ncols);
            for (std::size_t c = 0; c < ncols; ++c) effective.push_back({c});
        } else {
            effective = blocks_;
        }

        std::vector<Matrix> out;
        out.reserve(effective.size());
        for (const auto& idx : effective) {
            Matrix block(nrows, std::vector<T>(idx.size()));
            for (std::size_t r = 0; r < nrows; ++r) {
                for (std::size_t j = 0; j < idx.size(); ++j) {
                    if (idx[j] >= ncols) {
                        throw std::out_of_range("Block column index out of range");
                    }
                    block[r][j] = X[r][idx[j]];
                }
            }
            out.push_back(std::move(block));
        }
        return out;
    }

    // Horizontally stack blocks back into one matrix (np.hstack).
    static Matrix stack_blocks(const std::vector<Matrix>& blocks) {
        const std::size_t nrows = blocks.front().size();
        std::size_t ncols = 0;
        for (const auto& b : blocks) ncols += b.front().size();

        Matrix out(nrows, std::vector<T>(ncols));
        std::size_t offset = 0;
        for (const auto& b : blocks) {
            const std::size_t bw = b.front().size();
            for (std::size_t r = 0; r < nrows; ++r) {
                for (std::size_t j = 0; j < bw; ++j) out[r][offset + j] = b[r][j];
            }
            offset += bw;
        }
        return out;
    }

    static Matrix transpose(const Matrix& X) {
        const std::size_t nrows = X.size();
        const std::size_t ncols = X.front().size();
        Matrix out(ncols, std::vector<T>(nrows));
        for (std::size_t r = 0; r < nrows; ++r) {
            for (std::size_t c = 0; c < ncols; ++c) out[c][r] = X[r][c];
        }
        return out;
    }

    void fit_blocks(const std::vector<Matrix>& blocks) {
        scaling_params_.clear();
        scaling_params_.reserve(blocks.size());
        for (const auto& block : blocks) {
            T bmin = std::numeric_limits<T>::infinity();
            T bmax = -std::numeric_limits<T>::infinity();
            for (const auto& row : block) {
                for (T v : row) {
                    bmin = std::min(bmin, v);
                    bmax = std::max(bmax, v);
                }
            }
            scaling_params_.push_back({bmin, bmax});
        }
        is_fitted_ = true;
    }

    // x' = (x - min) / (max - min) * (hi - lo) + lo   (shared min/max per block)
    void scale_block_inplace(Matrix& block, const MinMax& p) const {
        const T lo = feature_range_.first;
        const T hi = feature_range_.second;
        const T span = p.max - p.min;
        const T denom = (span != T(0)) ? span : T(1); // guard constant blocks
        for (auto& row : block) {
            for (T& v : row) {
                v = (v - p.min) / denom * (hi - lo) + lo;
            }
        }
    }

    void inverse_block_inplace(Matrix& block, const MinMax& p) const {
        const T lo = feature_range_.first;
        const T hi = feature_range_.second;
        const T range = hi - lo;
        const T denom = (range != T(0)) ? range : T(1);
        for (auto& row : block) {
            for (T& v : row) {
                v = (v - lo) / denom * (p.max - p.min) + p.min;
            }
        }
    }

    // ------------------- minimal JSON (this schema only) -------------------

    static std::string json_num(double v) {
        std::ostringstream ss;
        ss.precision(17);
        ss << v;
        std::string s = ss.str();
        // Ensure Python-compatible floats like "0.0" rather than "0"
        if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
            s.find("inf") == std::string::npos && s.find("nan") == std::string::npos) {
            s += ".0";
        }
        return s;
    }

    static std::size_t find_key(const std::string& text, const std::string& key) {
        const std::string pat = "\"" + key + "\"";
        const std::size_t pos = text.find(pat);
        if (pos == std::string::npos) {
            throw std::runtime_error("Missing key in scaler file: " + key);
        }
        return text.find(':', pos + pat.size()) + 1;
    }

    static double parse_number_at(const std::string& text, std::size_t& i) {
        while (i < text.size() && (std::isspace(static_cast<unsigned char>(text[i])))) ++i;
        std::size_t end = i;
        while (end < text.size() &&
               (std::isdigit(static_cast<unsigned char>(text[end])) ||
                text[end] == '-' || text[end] == '+' || text[end] == '.' ||
                text[end] == 'e' || text[end] == 'E')) {
            ++end;
        }
        const double v = std::stod(text.substr(i, end - i));
        i = end;
        return v;
    }

    static std::pair<double, double> parse_feature_range(const std::string& text) {
        std::size_t i = find_key(text, "feature_range");
        i = text.find('[', i) + 1;
        const double lo = parse_number_at(text, i);
        i = text.find(',', i) + 1;
        const double hi = parse_number_at(text, i);
        return {lo, hi};
    }

    static bool parse_bool_field(const std::string& text, const std::string& key) {
        std::size_t i = find_key(text, key);
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        return text.compare(i, 4, "true") == 0;
    }

    static std::vector<MinMax> parse_scaling_params(const std::string& text) {
        std::size_t i = find_key(text, "variable_scaling_params");
        const std::size_t start = text.find('[', i);
        // Find matching closing bracket of the array.
        int depth = 0;
        std::size_t end = start;
        for (; end < text.size(); ++end) {
            if (text[end] == '[') ++depth;
            else if (text[end] == ']' && --depth == 0) break;
        }
        const std::string arr = text.substr(start, end - start + 1);

        std::vector<MinMax> params;
        std::size_t pos = 0;
        while ((pos = arr.find("\"min\"", pos)) != std::string::npos) {
            std::size_t j = arr.find(':', pos) + 1;
            const double mn = parse_number_at(arr, j);
            std::size_t mp = arr.find("\"max\"", j);
            j = arr.find(':', mp) + 1;
            const double mx = parse_number_at(arr, j);
            params.push_back({static_cast<T>(mn), static_cast<T>(mx)});
            pos = j;
        }
        return params;
    }

    static Blocks parse_blocks(const std::string& text) {
        std::size_t i = find_key(text, "blocks");
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        if (text.compare(i, 4, "null") == 0) return {};

        // Parse [[...], [...], ...]
        if (text[i] != '[') throw std::runtime_error("Malformed 'blocks' field");
        Blocks blocks;
        ++i; // past outer '['
        while (i < text.size()) {
            while (i < text.size() &&
                   (std::isspace(static_cast<unsigned char>(text[i])) || text[i] == ',')) ++i;
            if (i >= text.size() || text[i] == ']') break;
            if (text[i] != '[') throw std::runtime_error("Malformed 'blocks' field");
            ++i; // past inner '['
            std::vector<std::size_t> idx;
            while (i < text.size() && text[i] != ']') {
                while (i < text.size() &&
                       (std::isspace(static_cast<unsigned char>(text[i])) || text[i] == ',')) ++i;
                if (text[i] == ']') break;
                idx.push_back(static_cast<std::size_t>(parse_number_at(text, i)));
            }
            ++i; // past inner ']'
            blocks.push_back(std::move(idx));
        }
        return blocks;
    }
};

// Convenience aliases
using MinMaxScalerF = MinMaxScaler<float>;
using MinMaxScalerD = MinMaxScaler<double>;

#endif // MINMAXSCALER_HPP
