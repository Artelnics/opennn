// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/statistics.h"
#include "opennn/core/parallel_algorithms.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/random_utilities.h"

#include <utility>

#include <Eigen/Dense>

namespace opennn
{

template <typename GetValue>
static MomentAccumulator accumulate_moments(Index size, GetValue&& value_at)
{
    MomentAccumulator moments;

    for (Index i = 0; i < size; ++i)
        moments.add(value_at(i));

    return moments;
}

static Index clamped_bin(float value, float origin, float inv_length, Index bins_number)
{
    const float estimate = (value - origin) * inv_length;
    // Clamp before converting: degenerate or subnormal bin widths can produce
    // NaN/infinity, whose conversion to Index is undefined. refined_bin still
    // checks the actual boundaries after choosing this initial estimate.
    if (!(estimate > 0)) return 0;
    if (estimate >= float(bins_number - 1)) return bins_number - 1;
    return Index(estimate);
}

static Index refined_bin(float value, float origin, float inv_length,
                  const VectorR& minimums, const VectorR& maximums)
{
    const Index bins_number = minimums.size();

    Index j = clamped_bin(value, origin, inv_length, bins_number);

    while (j > 0 && value < minimums(j)) j--;
    while (j < bins_number - 1 && value >= maximums(j)) j++;

    return j;
}

template <typename SkipValue>
static void fill_frequencies(const VectorR& data, float origin, float inv_length,
                      const VectorR& minimums, const VectorR& maximums,
                      VectorR& frequencies, SkipValue&& skip)
{
    for (Index i = 0; i < data.size(); ++i)
    {
        const float value = data(i);

        if (skip(value)) continue;

        frequencies(refined_bin(value, origin, inv_length, minimums, maximums))++;
    }
}

Descriptives::Descriptives(float new_minimum,
                           float new_maximum,
                           float new_mean,
                           float new_standard_deviation) :
    minimum(new_minimum),
    maximum(new_maximum),
    mean(new_mean),
    standard_deviation(new_standard_deviation)
{
}

void Descriptives::set(const float new_minimum, float new_maximum,
                       float new_mean, float new_standard_deviation)
{
    minimum = new_minimum;
    maximum = new_maximum;
    mean = new_mean;
    standard_deviation = new_standard_deviation;
}

BoxPlot::BoxPlot(float new_minimum,
                 float new_first_quartile,
                 float new_median,
                 float new_third_quartile,
                 float new_maximum)
    : minimum(new_minimum),
      first_quartile(new_first_quartile),
      median(new_median),
      third_quartile(new_third_quartile),
      maximum(new_maximum)
{
}

float minimum(const VectorR& vector)
{
    return vector.size() == 0 ? QUIET_NAN : vector.minCoeff();
}

float maximum(const VectorR& vector)
{
    return vector.size() == 0 ? QUIET_NAN : vector.maxCoeff();
}

float mean(const VectorR& vector)
{
    const MomentAccumulator moments = accumulate_moments(vector.size(), [&](Index i) { return vector(i); });

    return moments.count > 0 ? float(moments.sum / double(moments.count)) : QUIET_NAN;
}

float variance(const VectorR& vector)
{
    return float(accumulate_moments(vector.size(), [&](Index i) { return vector(i); }).variance());
}

float standard_deviation(const VectorR& vector)
{
    return sqrt(variance(vector));
}

float median(const VectorR& input_vector)
{
    VectorR valid = filter_missing_values(input_vector);
    const Index size = valid.size();

    if (size == 0) return QUIET_NAN;

    sort(valid.data(), valid.data() + size);

    return (size % 2 == 0)
        ? (valid(size/2 - 1) + valid(size/2)) / 2.0f
        : valid(size/2);
}

VectorR quartiles(const VectorR& data)
{
    VectorR valid_data = filter_missing_values(data);
    const Index new_size = valid_data.size();

    if (new_size == 0)
        return VectorR::Constant(3, QUIET_NAN);

    sort(valid_data.data(), valid_data.data() + new_size);

    VectorR quartiles(3);

    if (new_size == 1)
        quartiles.setConstant(valid_data(0));
    else if (new_size == 2)
    {
        const float v0 = valid_data(0);
        const float v1 = valid_data(1);
        quartiles(0) = v0 + 0.25f * (v1 - v0);
        quartiles(1) = v0 + 0.50f * (v1 - v0);
        quartiles(2) = v0 + 0.75f * (v1 - v0);
    }
    else if (new_size == 3)
    {
        quartiles(0) = (valid_data(0) + valid_data(1)) / 2.0f;
        quartiles(1) = valid_data(1);
        quartiles(2) = (valid_data(1) + valid_data(2)) / 2.0f;
    }
    else
    {
        const Index half_size = new_size / 2;

        quartiles(0) = median(VectorR(valid_data.head(half_size)));
        quartiles(1) = median(valid_data);
        quartiles(2) = median(VectorR(valid_data.tail(half_size)));
    }

    return quartiles;
}

BoxPlot box_plot(const VectorR& vector)
{
    const VectorR valid = filter_missing_values(vector);

    if (valid.size() == 0) return {};

    const VectorR quartiles = opennn::quartiles(valid);
    return {minimum(valid), quartiles(0), quartiles(1), quartiles(2), maximum(valid)};
}

BoxPlot box_plot(const VectorR& data, const vector<Index>& indices)
{
    if (data.size() == 0 || indices.empty())
        return {};

    return box_plot(VectorR(data(indices)));
}

Histogram histogram(const VectorR& new_vector, Index bins_number)
{
    throw_if(bins_number <= 0, "histogram: bins_number must be positive (got {}).", bins_number);

    const Index size = new_vector.size();

    // Up to bins_number distinct values, each one is a bin with its exact count.
    map<float, Index> counts;

    for (Index i = 0; i < size && ssize(counts) <= bins_number; ++i)
        if (!isnan(new_vector(i)))
            ++counts[new_vector(i)];

    if (counts.empty())
        return Histogram{VectorR::Constant(bins_number, QUIET_NAN),
                         VectorR::Constant(bins_number, QUIET_NAN),
                         VectorR::Constant(bins_number, QUIET_NAN),
                         VectorR::Zero(bins_number)};

    if (ssize(counts) <= bins_number)
    {
        VectorR values(ssize(counts));
        VectorR frequencies(ssize(counts));

        Index j = 0;

        for (const auto& [value, count] : counts)
        {
            values(j) = value;
            frequencies(j++) = float(count);
        }

        return Histogram{values, values, values, std::move(frequencies)};
    }

    VectorR minimums(bins_number);
    VectorR maximums(bins_number);
    VectorR centers(bins_number);
    VectorR frequencies = VectorR::Zero(bins_number);

    // Missing values are NaN: Eigen's default reductions returned NaN for them (#356).
    const float min = new_vector.minCoeff<PropagateNumbers>();
    const float max = new_vector.maxCoeff<PropagateNumbers>();

    const float length = (max - min) /float(bins_number);
    const float inv_length = 1.0f / length;

    for (Index i = 0; i < bins_number; ++i)
    {
        minimums(i) = min + i * length;
        maximums(i) = min + (i + 1) * length;
        centers(i)  = min + (i + 0.5f) * length;
    }

    fill_frequencies(new_vector, min, inv_length, minimums, maximums, frequencies,
                     [&](float value) { return isnan(value) || value < minimums(0); });

    return Histogram{std::move(minimums), std::move(maximums), std::move(centers), std::move(frequencies)};
}

Histogram histogram_centered(const VectorR& values, float center, Index bins_number)
{
    throw_if(bins_number <= 0, "histogram_centered: bins_number must be positive (got {}).", bins_number);

    // Equal, contiguous bins as wide as the regular histogram's, laid out so that
    // one of them is centred on `center` (with an even count, the lower middle one).
    // Values beyond either end fall into the nearest end bin; missing values are skipped.
    const float range = values.size() == 0
        ? 0.0f
        : values.maxCoeff<PropagateNumbers>() - values.minCoeff<PropagateNumbers>();
    const float width = range / float(bins_number);
    const Index middle = (bins_number - 1) / 2;
    const float first_edge = center - (float(middle) + 0.5f) * width;

    const VectorR offsets = VectorR::LinSpaced(bins_number, 0.0f, float(bins_number - 1));
    const VectorR minimums = (first_edge + offsets.array() * width).matrix();
    const VectorR maximums = (minimums.array() + width).matrix();
    const VectorR centers = (center + (offsets.array() - float(middle)) * width).matrix();

    VectorR frequencies = VectorR::Zero(bins_number);
    fill_frequencies(values, first_edge, 1.0f / width, minimums, maximums, frequencies,
                     [](float value) { return isnan(value); });

    return Histogram{minimums, maximums, centers, frequencies};
}

vector<Descriptives> descriptives(const MatrixR& matrix)
{
    vector<Index> rows(size_t(matrix.rows()));
    vector<Index> columns(size_t(matrix.cols()));
    iota(rows.begin(), rows.end(), 0);
    iota(columns.begin(), columns.end(), 0);

    return descriptives(matrix, rows, columns);
}

vector<Descriptives> descriptives(const MatrixR& matrix,
                                  const vector<Index>& row_indices,
                                  const vector<Index>& column_indices)
{
    const Index row_indices_size = ssize(row_indices);
    const Index column_indices_size = ssize(column_indices);

    vector<Descriptives> descriptives_results(column_indices_size);

    #pragma omp parallel for
    for (Index j = 0; j < column_indices_size; ++j)
    {
        const Index column_index = column_indices[j];

        descriptives_results[j] = accumulate_moments(row_indices_size,
            [&](Index i) { return matrix(row_indices[i], column_index); }).descriptives();
    }

    return descriptives_results;
}

VectorR mean(const MatrixR& matrix)
{
    // Sums in double: a float sum stops growing at 2^24 and loses digits long before.
    const auto finite = matrix.array().isFinite();
    const Eigen::VectorXd sums = finite.select(matrix.array().cast<double>(), 0.0).colwise().sum();
    const Eigen::VectorXd counts = finite.cast<double>().colwise().sum();

    return (counts.array() > 0.0).select(sums.array() / counts.array(), double(QUIET_NAN)).cast<float>();
}

VectorR mean(const MatrixR& matrix, const vector<Index>& row_indices, const vector<Index>& column_indices)
{
    const Index row_indices_size = row_indices.size();
    const Index column_indices_size = column_indices.size();

    if (row_indices_size == 0 || column_indices_size == 0) return {};

    VectorR means(column_indices_size);

    for (Index j = 0; j < column_indices_size; ++j)
    {
        const Index column_index = column_indices[j];

        const MomentAccumulator moments = accumulate_moments(row_indices_size,
            [&](Index i) { return matrix(row_indices[i], column_index); });

        means(j) = moments.count > 0 ? float(moments.sum / double(moments.count)) : QUIET_NAN;
    }

    return means;
}

VectorR median(const MatrixR& matrix,
               const vector<Index>& row_indices,
               const vector<Index>& column_indices)
{
    const Index column_indices_size = ssize(column_indices);

    VectorR medians(column_indices_size);

    for (Index j = 0; j < column_indices_size; ++j)
        medians(j) = median(VectorR(matrix(row_indices, column_indices[j])));

    return medians;
}

Index minimal_index(const VectorR& vector)
{
    Index index = 0;
    if (vector.size() > 0)
        vector.minCoeff<PropagateNumbers>(&index);
    return index;
}

Index maximal_index(const VectorR& vector)
{
    Index index = 0;
    if (vector.size() > 0)
        vector.maxCoeff<PropagateNumbers>(&index);
    return index;
}

VectorI maximal_indices(const VectorR& data, Index count)
{
    vector<Index> indices(data.size());
    iota(indices.begin(), indices.end(), 0);

    count = min(count, ssize(data));

    partial_sort(indices.begin(), indices.begin() + count, indices.end(),
                 [&data](Index i, Index j) {
                     if (data(i) == data(j)) return i < j;
                     return data(i) > data(j);
                 });

    return Map<VectorI>(indices.data(), count);
}

VectorI calculate_rank(const VectorR& vector)
{
    const Index size = vector.size();

    VectorI rank(size);
    iota(rank.data(), rank.data() + rank.size(), 0);

    const auto key = [&](Index i)
    {
        return isnan(vector[i]) ? POS_INFINITY : vector[i];
    };

    sort_parallel_if_large(
        rank.data(), rank.data() + rank.size(),
        [&](Index i, Index j)
        {
            const float left = key(i);
            const float right = key(j);
            if (left == right) return i < j;
            return left < right;
        });

    return rank;
}

VectorR filter_missing_values(const VectorR& x)
{
    vector<Index> valid;
    valid.reserve(x.size());

    for (Index i = 0; i < x.size(); ++i)
        if (isfinite(x(i))) valid.push_back(i);

    return x(valid);
}


vector<VectorI> nearest_neighbors(const MatrixR& distances, Index neighbors_number)
{
    const Index points_number = distances.rows();

    neighbors_number = min(neighbors_number, points_number - 1);

    vector<VectorI> neighbors(points_number);

    for (Index i = 0; i < points_number; i++)
    {
        VectorR point_distances = distances.row(i).transpose();

        point_distances(i) = MAX;

        neighbors[i] = maximal_indices(-point_distances, neighbors_number);
    }

    return neighbors;
}


VectorR neighbor_distances(const MatrixR& points, const Index neighbors_number)
{
    const Index points_number = points.rows();

    if (points_number < 2 || neighbors_number < 1)
        return VectorR::Constant(points_number, MAX);

    const MatrixR distances = calculate_distances(points);

    const vector<VectorI> neighbors = nearest_neighbors(distances, neighbors_number);

    VectorR farthest_neighbor_distances(points_number);

    for (Index i = 0; i < points_number; i++)
        farthest_neighbor_distances(i) = distances(i, neighbors[i](neighbors[i].size() - 1));

    return farthest_neighbor_distances;
}


void farthest_point_fill(const MatrixR& distances, vector<Index>& selection, const Index quota)
{
    const Index points_number = distances.rows();

    VectorR minimum_distance = VectorR::Constant(points_number, MAX);

    for (const Index point : selection)
        minimum_distance = minimum_distance.cwiseMin(distances.col(point));

    for (const Index point : selection)
        minimum_distance(point) = -MAX;

    while (ssize(selection) < quota)
    {
        Index farthest = 0;
        minimum_distance.maxCoeff(&farthest);

        if (minimum_distance(farthest) < 0.0f) break;

        selection.push_back(farthest);
        minimum_distance = minimum_distance.cwiseMin(distances.col(farthest));
        minimum_distance(farthest) = -MAX;
    }
}


vector<Index> ranked_indices(const VectorR& data)
{
    vector<Index> indices(data.size());
    iota(indices.begin(), indices.end(), 0);

    sort(indices.begin(), indices.end(),
         [&data](Index i, Index j) {
             if (data(i) == data(j)) return i < j;
             return data(i) > data(j);
         });

    return indices;
}


VectorR minmax_score(const VectorR& values, const bool invert)
{
    const double smallest = double(values.minCoeff());
    const double range = double(values.maxCoeff()) - smallest;

    if (range < EPSILON)
        return VectorR::Constant(values.size(), invert ? 1.0f : 0.0f);

    const VectorR normalized = ((values.cast<double>().array() - smallest) / range).cast<float>();

    return VectorR(invert ? (1.0f - normalized.array()).matrix() : normalized);
}


MatrixR minmax_score(const MatrixR& values)
{
    MatrixR scores(values.rows(), values.cols());

    for (Index j = 0; j < values.cols(); j++)
        scores.col(j) = minmax_score(VectorR(values.col(j)));

    return scores;
}


vector<Index> extreme_indices(const MatrixR& values)
{
    vector<Index> extremes;

    extremes.reserve(size_t(2*values.cols()));

    for (Index j = 0; j < values.cols(); j++)
    {
        extremes.push_back(maximal_index(values.col(j)));
        extremes.push_back(minimal_index(values.col(j)));
    }

    return extremes;
}

}
