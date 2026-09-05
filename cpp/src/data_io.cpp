#include "data_io.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool parse_double(const std::string& tok, double& out) {
  if (tok.empty()) {
    return false;
  }
  const char* s = tok.c_str();
  char* end = nullptr;
  out = std::strtod(s, &end);
  return end != nullptr && end != s && *end == '\0';
}

bool parse_int_strict(const std::string& tok, int& out) {
  if (tok.empty()) {
    return false;
  }
  size_t i = 0;
  if (tok[i] == '+' || tok[i] == '-') {
    i++;
  }
  if (i >= tok.size()) {
    return false;
  }
  for (size_t j = i; j < tok.size(); ++j) {
    if (tok[j] < '0' || tok[j] > '9') {
      return false;
    }
  }
  out = std::atoi(tok.c_str());
  return true;
}

}  // namespace

bool load_matrix(const std::string& path, Eigen::MatrixXd& out) {
  std::ifstream f(path);
  if (!f) {
    return false;
  }

  std::vector<std::vector<double>> rows;
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    std::istringstream iss(line);
    std::string tok;
    std::vector<double> row;
    while (iss >> tok) {
      double v = 0.0;
      if (!parse_double(tok, v)) {
        return false;
      }
      row.push_back(v);
    }
    if (!row.empty()) {
      rows.push_back(std::move(row));
    }
  }
  if (rows.empty()) {
    return false;
  }

  const Eigen::Index cols = static_cast<Eigen::Index>(rows[0].size());
  for (const auto& r : rows) {
    if (static_cast<Eigen::Index>(r.size()) != cols) {
      return false;
    }
  }
  out = Eigen::MatrixXd(static_cast<Eigen::Index>(rows.size()), cols);
  for (Eigen::Index i = 0; i < rows.size(); ++i) {
    for (Eigen::Index j = 0; j < cols; ++j) {
      out(i, j) = rows[i][j];
    }
  }
  return true;
}

bool load_result_txt(const std::string& path,
                     std::map<int, std::pair<double, double>>& ref) {
  std::ifstream f(path);
  if (!f) {
    return false;
  }
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    std::istringstream iss(line);
    std::vector<std::string> toks;
    std::string tok;
    while (iss >> tok) {
      toks.push_back(tok);
    }
    if (toks.size() < 3) {
      continue;
    }
    int idx = 0;
    if (!parse_int_strict(toks[0], idx)) {
      continue;
    }
    double a = 0.0;
    double b = 0.0;
    if (!parse_double(toks[1], a) || !parse_double(toks[2], b)) {
      continue;
    }
    ref[idx] = {a, b};
  }
  return true;
}

// Matches 2D and 3D points by the id column (last column of each matrix)
// using a two-pointer merge on exact double equality.
// NOTE: ids are assumed unique within each input (true for the calibration
// data); unlike np.intersect1d, duplicates are not deduplicated here.
void match_points(const Eigen::MatrixXd& w3d, const Eigen::MatrixXd& uv,
                  Eigen::MatrixXd& w, Eigen::MatrixXd& uv_matched) {
  const int id_col_w = w3d.cols() - 1;
  const int id_col_u = uv.cols() - 1;

  std::vector<std::pair<double, int>> iw;
  std::vector<std::pair<double, int>> iu;
  iw.reserve(w3d.rows());
  iu.reserve(uv.rows());
  for (int i = 0; i < w3d.rows(); ++i) {
    iw.push_back({w3d(i, id_col_w), i});
  }
  for (int i = 0; i < uv.rows(); ++i) {
    iu.push_back({uv(i, id_col_u), i});
  }

  auto cmp = [](const std::pair<double, int>& a,
                const std::pair<double, int>& b) {
    if (a.first != b.first) {
      return a.first < b.first;
    }
    return a.second < b.second;
  };
  std::sort(iw.begin(), iw.end(), cmp);
  std::sort(iu.begin(), iu.end(), cmp);

  std::vector<int> ia;
  std::vector<int> ib;
  size_t p = 0;
  size_t q = 0;
  while (p < iu.size() && q < iw.size()) {
    if (iu[p].first == iw[q].first) {
      ia.push_back(iu[p].second);
      ib.push_back(iw[q].second);
      ++p;
      ++q;
    } else if (iu[p].first < iw[q].first) {
      ++p;
    } else {
      ++q;
    }
  }

  const int N = static_cast<int>(ia.size());
  w = Eigen::MatrixXd::Zero(N, 4);
  uv_matched = Eigen::MatrixXd::Zero(N, 3);
  for (int k = 0; k < N; ++k) {
    const int i = ia[k];
    const int j = ib[k];
    w(k, 0) = w3d(j, 0);
    w(k, 1) = w3d(j, 1);
    w(k, 2) = w3d(j, 2);
    w(k, 3) = 1.0;
    uv_matched(k, 0) = uv(i, 0);
    uv_matched(k, 1) = uv(i, 1);
    uv_matched(k, 2) = 1.0;
  }
}
