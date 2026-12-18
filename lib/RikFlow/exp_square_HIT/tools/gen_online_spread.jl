# The generators' spread ONLINE (2026-12-03, for tie-back Fig. B; Rik: "You could do this on online runs by taking
# history from them and then sampling different noise", "Add both in the same plot"). No fit, no Lux: the EXPORTED
# generator (`cnn_window!`, Float64) on the history of its own five long runs.
#
#     julia --startup-file=no --project=. exp_square_HIT/tools/gen_online_spread.jl <closure name> ... [--draws=32] [--every=10]
#
# (from lib/RikFlow; closures under output/TO_LSTM/step3/closures). Per run: the first 100 steps skipped, then every
# `every`-th step. The history is rebuilt from the run as the closure pushed it (`_push_scaled!`: the corrected level
# q*^m + dQ^m and q*^m): q*^m = q^{m+1} - dQ^m from the stored levels q (one column more than dQ) and corrections dQ,
# through `build_history` and the closure's own scaling and input map, as the record is in step3_data.jl. At each kept
# step `draws` samples of the next correction (fresh standard normals), their sd per QoI (target units). Gate / guard
# firings (dQ = 0) and the h steps after them are left out (`gate_keep`). Check: the run's realised dQ^n standardised by
# the samples' mean and sd at that step, rms per QoI (1 if the rebuilt history is the closure's own).
# Writes analysis/output/gen_online_spread_<closure>.jld2: per kept step the run's q*^n (raw) and the samples' sd.
using RikFlow
using JLD2, Printf, Statistics, Random
const RF = RikFlow
const gate_keep = RF.gate_keep
const CL = joinpath(@__DIR__, "..", "output", "TO_LSTM", "step3", "closures")
const OUT = joinpath(@__DIR__, "..", "..", "analysis", "output")
const NAMES = filter(a -> !startswith(a, "--"), ARGS)
argv(k, d) = (a = findfirst(startswith("--$k="), ARGS); a === nothing ? d : parse(Int, split(ARGS[a], "=")[2]))
const M, EVERY, SKIP0 = argv("draws", 32), argv("every", 10), 100

for name in NAMES
    dir = joinpath(CL, name)
    fit = RF.load_stochlstm(joinpath(dir, only(filter(f -> startswith(f, "StochLSTM_seed") && endswith(f, ".jld2"), readdir(dir)))))
    sp, w, sc = fit.spec, fit.weights, fit.scaling
    RF.is_generator(sp) || error("$name is not a generator")
    T = eltype(w.Wx)
    h, nq = sp.hist.h, sp.hist.n_qoi
    so, mo = vec(Float64.(sc.out_scaling.sigma)), vec(Float64.(sc.out_scaling.mu))
    P = Float64.(sc.input_map)
    st = RF.LSTMState(sp, T)
    rng = Xoshiro(20261203)
    qsv, sdv, zr = Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[]
    t0 = time()
    for f in sort(filter(f -> occursin(r"^data_online_tsim100\.0_replica\d\.jld2$", f), readdir(dir)))
        d = jldopen(io -> io["data_online"], joinpath(dir, f))
        q, dQ = Float64.(d.q), Float64.(d.dQ)
        N = size(dQ, 2)
        size(q, 2) == N + 1 || error("$f: q has $(size(q, 2)) columns, dQ $N")
        qs = q[:, 2:end] .- dQ                                       # q*^m, m = 1..N
        X, _, steps = RF.build_history(sp.hist, RF.scale_input(qs, sc.in_scaling), RF.scale_input(q, sc.in_scaling))
        Z = P * permutedims(Float64.(X))                             # the network's input, one column per step
        keep = gate_keep(dQ, h)
        sel = [j for j in eachindex(steps) if steps[j] > SKIP0 && (steps[j] - SKIP0) % EVERY == 0 && keep[steps[j]]]
        sd, qn, z = zeros(nq, length(sel)), zeros(nq, length(sel)), zeros(nq, length(sel))
        for (c, j) in enumerate(sel)
            s1, s2 = zeros(nq), zeros(nq)
            for _ in 1:M
                RF.cnn_window!(st, w, sp, view(Z, :, j:j); eps = randn(rng, T, nq))
                y = Float64.(st.y)
                s1 .+= y; s2 .+= y .^ 2
            end
            mu = s1 ./ M
            s = sqrt.(max.(s2 ./ M .- mu .^ 2, 0) .* (M / (M - 1)))
            n = steps[j]
            sd[:, c] = s
            qn[:, c] = qs[:, n]
            z[:, c] = ((dQ[:, n] .- mo) ./ so .- mu) ./ s
        end
        push!(qsv, qn); push!(sdv, sd); push!(zr, z)
        @printf("%-10s %s: %d of %d steps kept (%d masked), %.1f min\n", name, f, length(sel), N, count(!, keep),
                (time() - t0) / 60); flush(stdout)
    end
    Z = reduce(hcat, zr)
    @printf("%-10s check: realised dQ standardised by the samples, rms per QoI %s; mean %s\n", name,
            join((@sprintf("%.2f", sqrt(mean(abs2, Z[i, :]))) for i in 1:nq), " "),
            join((@sprintf("%+.2f", mean(Z[i, :])) for i in 1:nq), " "))
    mkpath(OUT)
    jldsave(joinpath(OUT, "gen_online_spread_$name.jld2"); qstar = reduce(hcat, qsv), sd = reduce(hcat, sdv),
            z = Z, draws = M, every = EVERY, skip0 = SKIP0)
end
