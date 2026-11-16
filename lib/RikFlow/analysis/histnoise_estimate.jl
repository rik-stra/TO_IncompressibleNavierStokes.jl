# The expectation of the noisy-start run, written before it (card analysis/cards/histnoise.md, 2026-11-11).
#
# How much spread does noise on LinReg1_nt's initial history add to its training hindcast? Linearised:
# the closure as deployed (`c`, scaled units) with the solver as persistence (q^{m+1*} = q^m: it carries the
# corrected level into the next predictor), so a perturbation of the initial window, dx = M η (training's
# window map, η ~ N(0, D Σ D) per lag), propagates as
#
#     δq^m = D c δx^m,   δx^m = [δq^{m*}; δq^{m-1}, δq^{m-1*}; ...] / sd_in,   δq^{m+1*} = δq^m,
#
# the window's own entries shifting out over h steps. The added variance at lead j, diag(G_j (I ⊗ DΣD) G_j'),
# is set against the clean run's ensemble variance at that lead (D6train_LinReg1_nt, pooled over its ICs),
# giving the spread ratio noisy/clean ≈ sqrt(1 + added / clean) if the extra noise is independent of the
# member's own draws (it is: a separate stream) and the error is unchanged.
#
#     julia --project=. analysis/histnoise_estimate.jl          (from lib/RikFlow; needs Distributions)
#
# `--measured` (added after the run, card Post hoc): the same ratio measured on the paired members, noisy minus
# clean (same IC, member and forecast draws), and the correlation of that difference with the clean member's
# deviation from its ensemble mean, which is what moves the spread ratio away from sqrt(1 + added/clean) in a
# 10-member ensemble.

include(joinpath(@__DIR__, "score_d6.jl"))
using Printf, Statistics, LinearAlgebra, Distributions

const OUTD = normpath(joinpath(HERE, "..", "exp_square_HIT", "output"))
const LAB = ("Z[0,6]", "E[0,6]", "Z[7,15]", "E[7,15]", "Z[16,32]", "E[16,32]")

"Training's window map (`window_map`, tools/lrs_noise_variant.jl:55)."
function window_map(n, h, isg)
    M = zeros(n * (2h + 1) + 1, n * h)
    for j in 1:h, i in 1:n, k in 1:h
        q = n + 2(k - 1) * n + i
        k >= j + 1 && (M[q, (j - 1) * n + i] = -1 / isg[i])
        k >= j && (M[q + n, (j - 1) * n + i] = -1 / isg[i])
    end
    return M
end

"""
    response(c, isg, osg, h, nsteps) -> G (n x n h x nsteps)

δq^{n+j-1} = G[:, :, j] η (raw units) for the linearised closure with the solver as persistence.
"""
function response(c, isg, osg, h, nsteps)
    n = length(isg)
    M = window_map(n, h, isg)
    # raw history perturbations as linear maps of η: Hq[:, :, k] = δq^{m-k}, Hs[:, :, k] = δq^{m-k*}
    Hq = zeros(n, n * h, h)
    Hs = zeros(n, n * h, h)
    for k in 1:h                                   # the initial window, M η, back in raw units
        Hq[:, :, k] = isg .* M[n .+ 2(k - 1) * n .+ (1:n), :]
        Hs[:, :, k] = isg .* M[2n .+ 2(k - 1) * n .+ (1:n), :]
    end
    qs = zeros(n, n * h)                           # δq^{n*} = 0: the predictor is the solver's
    G = zeros(n, n * h, nsteps)
    for j in 1:nsteps
        dx = zeros(size(c, 2), n * h)
        dx[1:n, :] = qs ./ isg
        for k in 1:h
            dx[n .+ 2(k - 1) * n .+ (1:n), :] = Hq[:, :, k] ./ isg
            dx[2n .+ 2(k - 1) * n .+ (1:n), :] = Hs[:, :, k] ./ isg
        end
        dq = osg .* (c * dx)                       # δq^m (raw)
        G[:, :, j] = dq
        Hq = cat(reshape(dq, n, n * h, 1), Hq[:, :, 1:(h - 1)]; dims = 3)
        Hs = cat(reshape(qs, n, n * h, 1), Hs[:, :, 1:(h - 1)]; dims = 3)
        qs = dq                                    # persistence: δq^{m+1*} = δq^m
    end
    return G
end

function main()
    f = joinpath(OUTD, "TO_LRS", "LinReg1_nt", "LinReg.jld2")
    c, sd, sc, h = load(f, "c", "stoch_distr", "scaling", "hist_len")
    c = Matrix{Float64}(c)
    isg, osg = vec(sc.in_scaling.sigma), vec(sc.out_scaling.sigma)
    n = length(isg)
    Sig = Matrix(cov(sd))
    T = kron(Matrix(1.0I, h, h), Diagonal(osg) * Sig * Diagonal(osg))
    leads = [1, 2, 3, 5, 10, 25, 50, 100, 200, 400, 1000]
    G = response(c, isg, osg, h, maximum(leads))
    add = [dot(G[i, :, j], T * G[i, :, j]) for i in 1:n, j in 1:maximum(leads)]
    truth = load_truth()
    fc, tr = assemble(load_members(joinpath(OUTD, "D6train_LinReg1_nt")), truth, leads)
    mom = cell_moments(fc, tr)
    println("LinReg1_nt, noise on the initial history, linearised (solver as persistence):")
    println("added sd / clean ensemble sd, and the expected spread ratio noisy/clean = sqrt(1 + added/clean)")
    @printf("%6s %8s  %s\n", "lead", "TU", join((@sprintf("%-16s", l) for l in LAB), ""))
    for (jj, j) in enumerate(leads)
        v = vec(mean(mom.V[:, :, jj]; dims = 1))
        r = sqrt.(add[:, j] ./ v)
        @printf("%6d %8.4f  %s\n", j, j * 2.5e-3,
                join((@sprintf("%5.3f -> %5.3f  ", r[i], sqrt(1 + r[i]^2)) for i in 1:n), ""))
    end
    println("\ndrawn sd per step (raw): ", join((@sprintf("%.3g", osg[i] * sqrt(Sig[i, i])) for i in 1:n), " "))
    println("sd of the first forecast correction's response to the window (raw): ",
            join((@sprintf("%.3g", sqrt(add[i, 1])) for i in 1:n), " "),
            "  (gain = ratio to the drawn sd: ",
            join((@sprintf("%.2f", sqrt(add[i, 1]) / (osg[i] * sqrt(Sig[i, i]))) for i in 1:n), " "), ")")
end

"""
    measured(; leads)

Per lead and QoI, from the paired members (the noisy run in `D6train_LinReg1_nt_hn`, the clean one in
`D6train_LinReg1_nt`): sd of d = noisy - clean over the members (pooled over ICs, centred per IC) over the clean
ensemble sd, the correlation of d with the clean member's deviation, and the spread ratio noisy/clean.
"""
function measured(; leads = [1, 5, 10, 25, 50, 100, 200, 400, 1000])
    truth = load_truth()
    en, ec = load_members(joinpath(OUTD, "D6train_LinReg1_nt_hn")), load_members(joinpath(OUTD, "D6train_LinReg1_nt"))
    en.ks == ec.ks || error("the two runs have different ICs")
    for k in en.ks
        first.(en.files[k]) == first.(ec.files[k]) || error("IC $k: the member lists differ")
    end
    fn, _ = assemble(en, truth, leads)
    fcl, _ = assemble(ec, truth, leads)
    any(isnan, fn) || any(isnan, fcl) ? error("a diverged member; mask it first") : nothing
    K, n, M, L = size(fn)
    cen(x) = x .- mean(x; dims = 3)
    d, a = cen(fn .- fcl), cen(fcl)
    println("measured on the paired members (noisy - clean): sd(d)/sd(clean) | corr(d, clean deviation) | spread ratio")
    @printf("%6s %8s  %s
", "lead", "TU", join((@sprintf("%-22s", l) for l in LAB), ""))
    for j in 1:L
        cells = String[]
        for i in 1:n
            vd, va = sum(abs2, d[:, i, :, j]), sum(abs2, a[:, i, :, j])
            vn = sum(abs2, cen(fn)[:, i, :, j])
            rho = sum(d[:, i, :, j] .* a[:, i, :, j]) / sqrt(vd * va)
            push!(cells, @sprintf("%5.3f %+5.2f %5.3f       ", sqrt(vd / va), rho, sqrt(vn / va)))
        end
        @printf("%6d %8.4f  %s
", leads[j], leads[j] * 2.5e-3, join(cells, ""))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    "--measured" in ARGS ? measured() : main()
end
