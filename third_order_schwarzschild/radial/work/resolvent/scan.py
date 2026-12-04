"""Diameter fits, independent circle projections and adjacent-pole diagnostics."""

import numpy as np
from numpy.polynomial import chebyshev as cheb


OFFSETS = np.array([.025, .055, .10, .16, .23, .31, .41, .52, .67, .83, 1.])
NODES = np.r_[-OFFSETS[::-1], OFFSETS]


def complex_columns(name, value):
    return {name+"_re": value.real, name+"_im": value.imag}


def fit_line(q, z, ray, degree):
    """Fit q*z=R+q*P_degree(q/ray) at sampled complex offsets q."""
    # Scale the polynomial in q/ray to keep the design well-conditioned.
    x = (q/ray).real
    basis = cheb.chebvander(x, degree)
    design = np.column_stack((np.ones(len(q)), x[:, None]*basis))
    coef = np.linalg.lstsq(design, q*z, rcond=None)[0]
    residue = coef[0]
    def regular(q_eval):
        return cheb.chebval(q_eval/ray, coef[1:])/ray
    return residue, regular


def frequency_scan(model, rhs, poles, drive, source_name):
    """Scan a previously prepared, frequency-independent RHS about three poles.

    Returns sampled regularized data, fits/windows diagnostics, and Laurent
    terms evaluated at the drive. Model.outgoing returns the infinity master
    coefficient; a nonlinear strain observable requires its extraction rule.
    """
    poles = np.asarray(poles, complex)
    direction = (drive-poles[1])/abs(drive-poles[1])
    sampling, diagnostics, summary = [], [], []
    z_drive = model.outgoing(drive, rhs)
    for n, pole in enumerate(poles):
        spacing = min(abs(pole-p) for i, p in enumerate(poles) if i != n)
        theta = 2*np.pi*(np.arange(32)+.27)/32
        circle_q = .19*spacing*np.exp(1j*theta)
        circle_z = np.array([model.outgoing(pole+q, rhs) for q in circle_q])
        circle_residue = np.mean(circle_q*circle_z)
        projection = model.algebraic_residue(pole, rhs)
        delta = drive-pole
        context = {"source": source_name, "ell": model.ell, "parity": model.parity,
                   "N": model.order, "overtone_n": n, **complex_columns("pole", pole)}
        for fraction in (.16, .20, .24):
            ray = fraction*spacing*direction
            q_line = ray*NODES
            z_line = np.array([model.outgoing(pole+q, rhs) for q in q_line])
            for degree in (3, 5, 7):
                residue, regular = fit_line(q_line, z_line, ray, degree)
                entry = dict(context, window_fraction=fraction, regular_degree=degree,
                             **complex_columns("line_R", residue),
                             **complex_columns("circle_R", circle_residue),
                             **complex_columns("algebraic_R", projection),
                             abs_diff_line_circle=abs(residue-circle_residue),
                             abs_diff_line_algebraic=abs(residue-projection))
                if n == 1:
                    pd = residue/delta
                    bg = regular(delta)
                    entry.update(**complex_columns("P_at_drive", bg),
                                 **complex_columns("R_over_delta_at_drive", pd),
                                 pole_fraction_test_only=abs(pd)/(abs(pd)+abs(bg)),
                                 withheld_drive_abs_error=abs(z_drive-pd-bg))
                diagnostics.append(entry)
                if not (degree == 7 and fraction == .24):
                    continue
                summary.append(dict(context, **complex_columns("drive", drive),
                                    **complex_columns("direct_z_at_drive", z_drive),
                                    **complex_columns("algebraic_R", projection),
                                    **complex_columns("algebraic_R_over_delta", projection/delta),
                                    abs_R_over_delta=abs(projection/delta)))
                samples = [("diameter", q_line, z_line), ("circle", circle_q, circle_z)]
                if n == 1:
                    samples.append(("withheld_drive", [delta], [z_drive]))
                for kind, qs, zs in samples:
                    for q, z in zip(qs, zs):
                        reg = regular(q)
                        fit = residue/q+reg
                        sampling.append(dict(context, sample=kind, **complex_columns("omega", pole+q),
                                             **complex_columns("q", q), **complex_columns("z_master", z),
                                             **complex_columns("qz_master", q*z),
                                             **complex_columns("line_fit", fit),
                                             **complex_columns("regular_fit", reg)))
    ratios = [r["abs_R_over_delta"]/summary[1]["abs_R_over_delta"] for r in summary]
    for row, ratio in zip(summary, ratios):
        row["selectivity_relative_to_n1_test_only"] = ratio
    return sampling, diagnostics, summary
