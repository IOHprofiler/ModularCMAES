#include "population.hpp"

void Population::reserve(const size_t columns)
{
    if (capacity() >= columns)
        return;
    // The new columns start at 0 (f at +inf), as in the constructor: the state that is saved
    // (#91) holds no uninitialized memory
    const auto c = static_cast<Eigen::Index>(columns);
    const Matrix zero = Matrix::Zero(X.rows(), c);
    X.conservativeResizeLike(zero);
    X_transformed.conservativeResizeLike(zero);
    Y.conservativeResizeLike(zero);
    Z.conservativeResizeLike(zero);
    S.conservativeResizeLike(zero);
    f.conservativeResizeLike(Vector::Constant(c, std::numeric_limits<Float>::infinity()));
    t.conservativeResizeLike(Vector::Zero(c));
}

void Population::sort()
{
    utils::sort_order(f.head(static_cast<Eigen::Index>(n)), order);
    reorder(order);
    n_ranked = std::numeric_limits<size_t>::max();
}

void Population::reorder(const std::vector<size_t> &idx)
{
    const Eigen::Index k = static_cast<Eigen::Index>(n);
    if (idx.size() != n)
        throw std::invalid_argument("Population.reorder: " + std::to_string(idx.size()) +
                                    " indices for " + std::to_string(n) + " individuals");

    // Gather each array into the scratch buffer, then copy it back
    if (scratch.rows() != X.rows() || scratch.cols() < k)
        scratch.resize(X.rows(), static_cast<Eigen::Index>(capacity()));
    if (scratch_vector.size() < k)
        scratch_vector.resize(static_cast<Eigen::Index>(capacity()));

    // Column by column: an Eigen index view would copy the index vector (an allocation)
    for (Matrix *m : {&X, &X_transformed, &Z, &Y, &S})
    {
        for (Eigen::Index j = 0; j < k; ++j)
            scratch.col(j) = m->col(static_cast<Eigen::Index>(idx[j]));
        m->leftCols(k) = scratch.leftCols(k);
    }
    for (Vector *v : {&f, &t})
    {
        for (Eigen::Index j = 0; j < k; ++j)
            scratch_vector(j) = (*v)(static_cast<Eigen::Index>(idx[j]));
        v->head(k) = scratch_vector.head(k);
    }
}

Population &Population::operator+=(const Population &other)
{
    // The active columns of other go directly after the active columns of this population
    const auto k = static_cast<Eigen::Index>(n), m = static_cast<Eigen::Index>(other.n);
    reserve(n + other.n);
    X.middleCols(k, m) = other.X.leftCols(m);
    X_transformed.middleCols(k, m) = other.X_transformed.leftCols(m);
    Y.middleCols(k, m) = other.Y.leftCols(m);
    Z.middleCols(k, m) = other.Z.leftCols(m);
    S.middleCols(k, m) = other.S.leftCols(m);
    f.segment(k, m) = other.f.head(m);
    t.segment(k, m) = other.t.head(m);
    n += other.n;
    n_ranked = std::numeric_limits<size_t>::max();
    n_pool = 0;
    return *this;
}

void Population::resize_cols(const size_t size)
{
    // Only the number of active columns changes; the buffers keep their capacity (elitism appends
    // the parents every generation, which would otherwise reallocate twice per generation), and
    // the columns from size on keep their contents (n_pool)
    n = std::min(size, n);
}

void Population::keep_only(const std::vector<size_t> &idx)
{
    for (const auto i : idx)
        if (i >= capacity())
            throw std::out_of_range("Population.keep_only: column " + std::to_string(i) + " of " +
                                    std::to_string(capacity()));
    X = X(Eigen::all, idx).eval();
    X_transformed = X_transformed(Eigen::all, idx).eval();
    Z = Z(Eigen::all, idx).eval();
    Y = Y(Eigen::all, idx).eval();
    S = S(Eigen::all, idx).eval();
    f = f(idx).eval();
    t = t(idx).eval();
    n = idx.size();
    n_ranked = std::numeric_limits<size_t>::max();
    n_pool = 0;
}

size_t Population::n_finite() const
{
    // f < +inf: neither +inf (not evaluated) nor NaN, which != +inf counted (#208)
    return (f.head(static_cast<Eigen::Index>(n)).array() < std::numeric_limits<Float>::infinity())
        .cast<size_t>()
        .sum();
}

std::ostream &operator<<(std::ostream &os, const Population &p)
{
    const auto k = static_cast<Eigen::Index>(p.n);
    os << "Population" << "\nx=\n"
       << p.X_transformed.leftCols(k) << "\ny=\n"
       << p.Y.leftCols(k) << "\nf=\n"
       << p.f.head(k).transpose();
    return os;
}
