# Rewrite long-run replica files without the velocity snapshots (`data_online.fields`).
#
# Every other top-level key is copied unchanged; `data_online` keeps all its other fields
# (q, dQ, tau, ...). The new file is written next to the original as `<file>.stripping`,
# checked bit for bit against the original (every kept field and every other key), and only
# then moved over the original. A file without `fields` is skipped.
#
# `params` holds CUDA and RikFlow types (ArrayType = CuArray, CUDABackend, FaceAverage), so the
# script must run in RikFlow's own environment: without those types JLD2 reconstructs them, and
# writing the reconstruction back corrupts `params`. The script refuses to run on any warning-free
# load that still yields a reconstructed type.
#
# Usage: julia --project=<lib/RikFlow> strip_fields.jl [--dry] file1.jld2 file2.jld2 ...

using CUDA, RikFlow, JLD2, Printf

# The runs were written with CUDA 5, where the backend type was `CUDA.CUDAKernels.CUDABackend`;
# CUDA 6 moved it to `CUDACore.CUDAKernels`. Map the old name onto the type so it loads as itself
# (the rewritten file then stores the CUDA 6 path; the values are unchanged and checked below).
const TYPEMAP = Dict{String,Any}("CUDA.CUDAKernels.CUDABackend" => CUDA.CUDABackend)
loadkey(f, k) = jldopen(g -> g[k], f, "r"; typemap = TYPEMAP)

isreconstructed(x) = occursin("Reconstruct", string(typeof(x))) || occursin("UnknownType", string(typeof(x)))
anyreconstructed(x::Type) = occursin("Reconstruct", string(x)) || occursin("UnknownType", string(x))
anyreconstructed(x::Union{Number,AbstractString,Symbol,Nothing,Module,Function}) = false
anyreconstructed(x::NamedTuple) = any(anyreconstructed, values(x))
anyreconstructed(x::Union{Tuple,AbstractArray}) = !(eltype(x) <: Number) && any(anyreconstructed, x)
anyreconstructed(x) = isreconstructed(x) ||
    (isstructtype(typeof(x)) && !(x isa Number) && any(anyreconstructed, (getfield(x, i) for i in 1:nfields(x))))

bitsame(a::AbstractArray{T}, b::AbstractArray{T}) where {T<:Union{AbstractFloat,Integer}} =
    size(a) == size(b) && reinterpret(UInt8, vec(collect(a))) == reinterpret(UInt8, vec(collect(b)))
bitsame(a::NamedTuple, b::NamedTuple) =
    propertynames(a) == propertynames(b) && all(bitsame(getproperty(a, k), getproperty(b, k)) for k in propertynames(a))
bitsame(a, b) = isequal(a, b)

function strip_one(src; dry = false)
    d = loadkey(src, "data_online")
    hasproperty(d, :fields) || return (:skipped, 0, 0)
    nf = length(d.fields)
    keep = Tuple(k for k in propertynames(d) if k != :fields)
    new = NamedTuple{keep}(Tuple(getproperty(d, k) for k in keep))
    others = Dict(k => loadkey(src, k) for k in keys(jldopen(identity, src, "r")) if k != "data_online")
    for (k, v) in others
        anyreconstructed(v) && error("$src: key $k loads as a reconstructed type; not rewriting")
    end
    anyreconstructed(new) && error("$src: data_online loads as a reconstructed type; not rewriting")
    dry && return (:dry, nf, filesize(src))
    tmp = src * ".stripping"
    jldopen(tmp, "w") do g
        for (k, v) in others
            g[k] = v
        end
        g["data_online"] = new
        g["fields_stripped"] = "data_online.fields ($nf velocity snapshots) removed 2026-11 to free disk; all other data unchanged"
    end
    # verify the new file against what was read from the original
    b = loadkey(tmp, "data_online")
    propertynames(b) == keep || error("$tmp: data_online fields $(propertynames(b)) != $keep")
    for k in keep
        bitsame(getproperty(d, k), getproperty(b, k)) || error("$tmp: data_online.$k differs")
    end
    for (k, v) in others
        bitsame(v, loadkey(tmp, k)) || error("$tmp: key $k differs")
    end
    before = filesize(src)
    mv(tmp, src; force = true)
    return (:stripped, nf, before - filesize(src))
end

function main(args)
    dry = "--dry" in args
    files = filter(!=("--dry"), args)
    freed = 0
    for f in files
        status, nf, b = strip_one(f; dry)
        freed += status == :skipped ? 0 : b
        @printf("%-9s %3d fields  %8.1f MB  %s\n", status, nf, b / 1e6, f)
        flush(stdout)
    end
    @printf("total %s: %.2f GB\n", dry ? "that would be freed (upper bound: whole file sizes)" : "freed", freed / 1e9)
end

main(ARGS)
