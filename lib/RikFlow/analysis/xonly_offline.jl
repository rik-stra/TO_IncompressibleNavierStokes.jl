# "X-only" mean model, offline check (card `analysis/cards/xonly.md`; lit note §5.6; Rik, 2026-11-11: "Yes, check it").
#
#     julia --startup-file=no --project=. analysis/xonly_offline.jl [--boot 500] [--block 200]
#
# At λ = 0 LinReg1's history (q, q*) spans (q*, dQ): it conditions on the past corrections, online on its own past draws.
# Two variants drop one half of the history (λ = 0, h = 5, LinReg1's target q^n, scaling and fit rows 405–3999):
#   A  [q*^n; q*^{n-1}; …; q*^{n-5}; 1]   the starred history only (default)
#   B  [q*^n; q^{n-1};  …; q^{n-5};  1]   the corrected history only
# each with its own MVG (Σ = the MLE of its residual on the fit rows), as LinReg1. Judged on 10–100 TU (rows 4001–40000),
# unit LinReg1's clean rms there (Table `tab: own-draws`):
#   1. the one-step error on the recorded history;
#   2. the response per unit draw √((error on noisy inputs / fitted noise)² − 1), Eq. window noise (white N(0, Σ) of the
#      variant's own Σ, anchored at the prediction step; `window_map` restricted to the variant's columns), exact;
#   3. the residual ACF on the recorded and on the noisy history (`resid_lagcov`), and its long-run variance ratio;
#   4. cond(X'X) of the scaled design on the fit rows.
# Intervals (90 %, as `emr_offline.jl`): 1–2 by a block bootstrap with fit and held-out blocks of 0.5 TU resampled
# independently and the least squares redone per replicate (from per-block Gram matrices of [X Y]); 3 by resampling the
# held-out blocks with the fit fixed. Wiring checks printed first: the full design's least squares is LinReg1's c, and its
# own-draw numbers are `noise_ar_offline.jl`'s.

include(normpath(joinpath(@__DIR__, "emr_offline.jl")))   # block_lagsums, block_moments, fci, ci + noise_ar_offline.jl

const XO_H = 5

"Column sets of LinReg1's design [q*^n; q^{n-1}, q*^{n-1}; …; q^{n-h}, q*^{n-h}; 1]: full, A (q* only), B (q only)."
function xo_cols(h)
    qk(k) = (NQ + 2(k - 1) * NQ + 1):(NQ + 2(k - 1) * NQ + NQ)          # q^{n-k}
    sk(k) = qk(k) .+ NQ                                                 # q*^{n-k}
    b = NQ * (2h + 1) + 1
    return (; full = collect(1:b), A = vcat(1:NQ, reduce(vcat, [collect(sk(k)) for k in 1:h]), b),
            B = vcat(1:NQ, reduce(vcat, [collect(qk(k)) for k in 1:h]), b))
end

"Per-block Gram matrices of Z = [Xs Ys] (and column sums) over blocks of `blen` rows."
function xo_blocks(Xs, Ys, blen)
    Z = hcat(Xs, Ys)
    N = size(Z, 1)
    nb = max(1, N ÷ blen)
    edges = [((b - 1) * blen + 1):(b == nb ? N : b * blen) for b in 1:nb]
    return (; G = [Z[r, :]' * Z[r, :] for r in edges], s = [vec(sum(Z[r, :]; dims = 1)) for r in edges],
            n = length.(edges), edges, nx = size(Xs, 2))
end

"The fit (least squares on columns `cols`) and its MVG from the selected fit blocks."
function xo_fit(Bf, sel, cols)
    G, s, N = sum(Bf.G[sel]), sum(Bf.s[sel]), sum(Bf.n[sel])
    y = (Bf.nx + 1):(Bf.nx + NQ)
    XtX, XtY, YtY = G[cols, cols], G[cols, y], G[y, y]
    c = XtX \ XtY
    E2 = (YtY .- c' * XtY .- XtY' * c .+ c' * XtX * c) ./ N              # E[r r'] (uncentred)
    mu = (s[y] .- c' * s[cols]) ./ N
    return (; c, mu, Sig = Matrix(Symmetric(E2 .- mu * mu')))
end

"Held-out uncentred E[r r'] of the fit `f` on the selected held-out blocks."
function xo_mse(Bh, sel, cols, f)
    G, N = sum(Bh.G[sel]), sum(Bh.n[sel])
    y = (Bh.nx + 1):(Bh.nx + NQ)
    return diag(G[y, y] .- f.c' * G[cols, y] .- G[y, cols] * f.c .+ f.c' * G[cols, cols] * f.c) ./ N
end

"The variance of the mean's response to the window's white draws N(0, Σ) (scaled units), per QoI."
xo_resp(f, Mc, osg, h) = diag(f.c' * Mc * kron(Matrix(1.0I, h, h), Diagonal(osg) * f.Sig * Diagonal(osg)) * Mc' * f.c)

"Items 1–2 for one replicate: error / LinReg1's clean rms, noisy / fitted, response, gain; for every column set."
function xo_stats(Bf, Bh, sf, sh, C, M, osg, h)
    out = Dict{Symbol,Any}()
    for k in (:full, :A, :B)
        cols = getproperty(C, k)
        f = xo_fit(Bf, sf, cols)
        mse = xo_mse(Bh, sh, cols, f)
        v = xo_resp(f, M[cols, :], osg, h)
        fitted = sqrt.(diag(f.Sig))
        ratio = sqrt.(mse .+ v) ./ fitted
        out[k] = (; f, clean = sqrt.(mse), noisy = sqrt.(mse .+ v), fitted, ratio,
                  resp = sqrt.(max.(ratio .^ 2 .- 1, 0.0)), gain = sqrt.(v ./ diag(f.Sig)))
    end
    for k in (:full, :A, :B)
        out[k] = merge(out[k], (; rel = out[k].clean ./ out[:full].clean))
    end
    return out
end

function xonly_main(; nboot = 500, blen = 200, seed = 1, io = stdout)
    m = load(joinpath(LRS, "LinReg1", "LinReg.jld2"))
    h = m["hist_len"]
    h == XO_H || error("LinReg1 has h = $h")
    rf = first(source_rows("LinReg1", m, Matrix(m["c"]); io = devnull))
    rh = (first(steps_of(10, 100)) + 1):min(last(steps_of(10, 100)), size(QR, 2) - 1)
    df, dh = heldout_design(m, rf), heldout_design(m, rh)
    osg = df.osg
    C = xo_cols(h)
    M = window_map(h, df.isg)
    Bf, Bh = xo_blocks(df.Xs, df.Ys, blen), xo_blocks(dh.Xs, dh.Ys, blen)
    allf, allh = 1:length(Bf.n), 1:length(Bh.n)
    s0 = xo_stats(Bf, Bh, allf, allh, C, M, osg, h)
    println(io, "==== X-only mean model, offline: LinReg1's target and scaling, λ = 0, h = $h; fit rows $(first(rf))-$(last(rf)) ",
            "(1-10 TU), held out $(first(rh))-$(last(rh)) (10-100 TU); unit LinReg1's clean rms held out")
    println(io, "     QoIs: ", join(LABELS, " "))
    # wiring: the full design is LinReg1
    cqr = df.Xs \ df.Ys
    @printf(io, "  check: full-design least squares vs LinReg1's c, prediction rel. %.1e (QR) / %.1e (Gram); Σ vs its MVG rel. %.1e\n",
            maximum(abs, df.Xs * (cqr .- Matrix(Matrix(m["c"])'))) / maximum(std(df.Ys; dims = 1)),
            maximum(abs, df.Xs * (s0[:full].f.c .- Matrix(Matrix(m["c"])'))) / maximum(std(df.Ys; dims = 1)),
            maximum(abs, s0[:full].f.Sig .- Matrix(cov(m["stoch_distr"]))) / maximum(diag(s0[:full].f.Sig)))
    ref = Dict(n => own_noise(n, rh) for n in ("LinReg1", "LinReg1_nt", "LinReg7"))
    @printf(io, "  check: noisy / drawn of the full design vs noise_ar_offline's LinReg1: max diff %.1e\n",
            maximum(abs, s0[:full].ratio .- ref["LinReg1"].noisy ./ ref["LinReg1"].sdraw))
    for k in (:full, :A, :B)
        @printf(io, "  cond(X'X), scaled design on the fit rows, %-4s %.2e (%d columns)\n", k,
                cond(df.Xs[:, getproperty(C, k)]' * df.Xs[:, getproperty(C, k)]), length(getproperty(C, k)))
    end
    # bootstrap of items 1-2
    rng = Xoshiro(seed)
    bs = [xo_stats(Bf, Bh, rand(rng, allf, length(allf)), rand(rng, allh, length(allh)), C, M, osg, h) for _ in 1:nboot]
    unit = ref["LinReg1"].clean
    println(io, "\n(1) error on the recorded history / LinReg1's | (2) response per unit draw √((noisy/fitted)² − 1) | gain √(response var / Σ)")
    for (k, lab) in ((:A, "A  q* only"), (:B, "B  q only"))
        println(io, "  ", lab)
        for i in 1:NQ
            @printf(io, "    %-9s %s | %s | %s | noisy/fitted %.3f\n", LABELS[i],
                    fci(s0[k].rel[i], [b[k].rel[i] for b in bs]; d = 3), fci(s0[k].resp[i], [b[k].resp[i] for b in bs]; d = 3),
                    fci(s0[k].gain[i], [b[k].gain[i] for b in bs]; d = 3), s0[k].ratio[i])
        end
    end
    println(io, "  references (deployed files, noise_ar_offline.jl; point):")
    for n in ("LinReg1", "LinReg1_nt", "LinReg7")
        q = ref[n]
        r = q.noisy ./ q.sdraw
        println(io, "    ", rpad(n, 11), "error ", fmt(q.clean ./ unit; d = 3), " | response ", fmt(sqrt.(max.(r .^ 2 .- 1, 0.0)); d = 3),
                " | gain ", fmt(q.gain; d = 3))
    end
    println(io, "    full design (recomputed) error ", fmt(s0[:full].rel; d = 3), " | response ", fmt(s0[:full].resp; d = 3))
    # (3) residual ACF, recorded and noisy history; long-run variance ratio (fit fixed, held-out blocks resampled)
    lags = (1, 2, 5, 10, 20)
    println(io, "\n(3) residual ACF at lags ", join(lags, " "), ", recorded | noisy history; long-run variance ratio (200 lags) recorded | noisy")
    acfrows = Dict{Symbol,Any}()
    for (k, lab) in ((:full, "LinReg1 (full)"), (:A, "A  q* only"), (:B, "B  q only"))
        cols = getproperty(C, k)
        f = s0[k].f
        Z = dh.Ys .- dh.Xs[:, cols] * f.c .- f.mu'
        AM = f.c' * M[cols, :]
        Gz = ar_lagcov(zeros(2, NQ), f.Sig, 200 + h)
        Wz = [window_lagcov(Gz, h, l) for l in 0:200]
        A = AM .* repeat(osg, h)'
        nz = [A * W * A' for W in Wz]
        B = block_lagsums(Z, 200, blen)
        zero6 = [zeros(NQ, NQ) for _ in 0:200]
        acfs(G) = [G[l + 1][i, i] / G[1][i, i] for l in 0:200, i in 1:NQ]
        lrv(a) = 1 .+ 2 .* vec(sum(a[2:end, :]; dims = 1))
        Gr, Gn = block_moments(B, allh, zero6; centre = true), block_moments(B, allh, nz; centre = true)
        ar, an = acfs(Gr), acfs(Gn)
        lb = map(1:nboot) do _
            sel = rand(rng, allh, length(allh))
            (lrv(acfs(block_moments(B, sel, zero6; centre = true))), lrv(acfs(block_moments(B, sel, nz; centre = true))))
        end
        println(io, "  ", lab)
        for i in 1:NQ
            @printf(io, "    %-9s %s |%s | %s | %s\n", LABELS[i], fmt(ar[[l + 1 for l in lags], i]), fmt(an[[l + 1 for l in lags], i]),
                    fci(lrv(ar)[i], [x[1][i] for x in lb]; d = 2), fci(lrv(an)[i], [x[2][i] for x in lb]; d = 2))
        end
        acfrows[k] = (; ar, an, lrv_r = lrv(ar), lrv_n = lrv(an))
    end
    # the criterion (card, written before the run)
    nt = ref["LinReg1_nt"].clean ./ unit
    println(io, "\n==== criterion (card): in Z[7,15] and E[7,15], response ≤ 0.80 and the error's CI upper end < LinReg1_nt's ",
            fmt(nt[3:4]; d = 3))
    verdict = Dict{Symbol,Bool}()
    for k in (:A, :B)
        ok = all(i -> s0[k].resp[i] <= 0.80 && ci([b[k].rel[i] for b in bs])[2] < nt[i], 3:4)
        verdict[k] = ok
        println(io, "  $k: ", ok ? "PASS -> worth coupled runs (Rik decides)" : "FAIL -> report, no runs")
    end
    return (; s0, bs, ref, acfrows, verdict)
end

if abspath(PROGRAM_FILE) == @__FILE__
    av(flag, default) = (i = findfirst(==(flag), ARGS); i === nothing ? default : ARGS[i + 1])
    xonly_main(; nboot = parse(Int, av("--boot", "500")), blen = parse(Int, av("--block", "200")))
end
