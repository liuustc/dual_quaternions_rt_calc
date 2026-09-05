#pragma once

#include <Eigen/Dense>
#include <map>
#include <string>
#include <utility>

// Load a whitespace-separated matrix of doubles. Rows follow file lines,
// blank lines are skipped. Returns false on parse failure.
bool load_matrix(const std::string& path, Eigen::MatrixXd& out);

// Parse result.txt: lines of "idx error runtime"; lines whose first token is
// not an integer are skipped (mirrors Python load_result_txt).
// Returns map idx -> (error, runtime).
bool load_result_txt(const std::string& path,
                     std::map<int, std::pair<double, double>>& ref);

// Strict mirror of numpy.intersect1d(uv_id, w3d_id, return_indices=True):
// correspondences sorted ascending by id, exact id equality.
// w3d / uv: rows of points, id in the last column.
// Outputs: w = [w3d_matched(:, :3), 1], uv_matched = [uv_matched(:, :2), 1].
void match_points(const Eigen::MatrixXd& w3d, const Eigen::MatrixXd& uv,
                  Eigen::MatrixXd& w, Eigen::MatrixXd& uv_matched);
