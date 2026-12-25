// Minimal Ipopt/MUMPS link-and-solve smoke test:
//   minimize (x0 - 1)^2 + (x1 - 2)^2  subject to x0 + x1 = 3
// The unique solution is x = (1, 2), objective 0.

#include <cmath>
#include <iostream>

#include <IpIpoptApplication.hpp>
#include <IpTNLP.hpp>

namespace {

class QuadraticNLP final : public Ipopt::TNLP {
public:
    bool get_nlp_info(Ipopt::Index& n, Ipopt::Index& m, Ipopt::Index& nnz_jac_g,
                      Ipopt::Index& nnz_h_lag, IndexStyleEnum& index_style) override {
        n = 2; m = 1; nnz_jac_g = 2; nnz_h_lag = 0;
        index_style = TNLP::C_STYLE;
        return true;
    }
    bool get_bounds_info(Ipopt::Index n, Ipopt::Number* x_l, Ipopt::Number* x_u,
                         Ipopt::Index m, Ipopt::Number* g_l, Ipopt::Number* g_u) override {
        for (Ipopt::Index i = 0; i < n; ++i) { x_l[i] = -1e19; x_u[i] = 1e19; }
        g_l[0] = 3.0; g_u[0] = 3.0;
        (void)m;
        return true;
    }
    bool get_starting_point(Ipopt::Index n, bool init_x, Ipopt::Number* x, bool init_z,
                            Ipopt::Number* z_L, Ipopt::Number* z_U, Ipopt::Index m,
                            bool init_lambda, Ipopt::Number* lambda) override {
        (void)z_L; (void)z_U; (void)m; (void)lambda;
        if (init_x) for (Ipopt::Index i = 0; i < n; ++i) x[i] = 0.0;
        return !init_z && !init_lambda;
    }
    bool eval_f(Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Number& obj_value) override {
        (void)n; (void)new_x;
        const double a = x[0] - 1.0, b = x[1] - 2.0;
        obj_value = a * a + b * b;
        return true;
    }
    bool eval_grad_f(Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Number* grad_f) override {
        (void)n; (void)new_x;
        grad_f[0] = 2.0 * (x[0] - 1.0);
        grad_f[1] = 2.0 * (x[1] - 2.0);
        return true;
    }
    bool eval_g(Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Index m, Ipopt::Number* g) override {
        (void)n; (void)new_x; (void)m;
        g[0] = x[0] + x[1];
        return true;
    }
    bool eval_jac_g(Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Index m,
                    Ipopt::Index nele_jac, Ipopt::Index* iRow, Ipopt::Index* jCol,
                    Ipopt::Number* values) override {
        (void)n; (void)x; (void)new_x; (void)m;
        if (values == nullptr) {
            iRow[0] = 0; jCol[0] = 0;
            iRow[1] = 0; jCol[1] = 1;
        } else {
            values[0] = 1.0; values[1] = 1.0;
        }
        (void)nele_jac;
        return true;
    }
    bool eval_h(Ipopt::Index, const Ipopt::Number*, bool, Ipopt::Number, Ipopt::Index,
                const Ipopt::Number*, bool, Ipopt::Index, Ipopt::Index*, Ipopt::Index*,
                Ipopt::Number*) override {
        return true;  // limited-memory Hessian approximation is used
    }
    void finalize_solution(Ipopt::SolverReturn, Ipopt::Index n, const Ipopt::Number* x,
                           const Ipopt::Number*, const Ipopt::Number*, Ipopt::Index,
                           const Ipopt::Number*, const Ipopt::Number*, Ipopt::Number obj_value,
                           const Ipopt::IpoptData*, Ipopt::IpoptCalculatedQuantities*) override {
        x_[0] = x[0]; x_[1] = x[1]; obj_ = obj_value; have_solution_ = true;
        (void)n;
    }
    bool have_solution() const { return have_solution_; }
    double x(int i) const { return x_[i]; }
    double objective() const { return obj_; }

private:
    double x_[2]{0.0, 0.0};
    double obj_ = 0.0;
    bool have_solution_ = false;
};

}  // namespace

int main() {
    Ipopt::SmartPtr<Ipopt::IpoptApplication> app = IpoptApplicationFactory();
    app->Options()->SetIntegerValue("print_level", 0);
    app->Options()->SetStringValue("sb", "yes");
    app->Options()->SetStringValue("linear_solver", "mumps");
    app->Options()->SetStringValue("hessian_approximation", "limited-memory");
    app->Options()->SetNumericValue("tol", 1e-10);

    const Ipopt::ApplicationReturnStatus init_status = app->Initialize();
    if (init_status != Ipopt::Solve_Succeeded) {
        std::cerr << "Ipopt initialize failed: " << init_status << "\n";
        return 1;
    }
    Ipopt::SmartPtr<QuadraticNLP> nlp = new QuadraticNLP();
    const Ipopt::ApplicationReturnStatus status = app->OptimizeTNLP(nlp);
    if (status != Ipopt::Solve_Succeeded || !nlp->have_solution()) {
        std::cerr << "Ipopt smoke solve failed: " << status << "\n";
        return 1;
    }
    const double err = std::hypot(nlp->x(0) - 1.0, nlp->x(1) - 2.0);
    std::cout << "Ipopt smoke solve: x=(" << nlp->x(0) << ", " << nlp->x(1) << ") obj=" << nlp->objective() << "\n";
    if (err > 1e-6) {
        std::cerr << "Ipopt smoke solution error too large: " << err << "\n";
        return 1;
    }
    return 0;
}
