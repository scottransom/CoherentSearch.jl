# What the ladder's pruned boxcar bank costs in S/N, against the full bank on every fold.
#
#     julia --project=. bench/ladder_pruning_loss.jl
#
# Noise-free: a pulse shape's harmonics are folded at every depth k = 1..6, filtered
# with each bank, and normalised by the exact noise of each boxcar sum
# (`_boxcar_shape!`'s variance).  The best S/N over folds, widths and bins is averaged
# over the pulse's phase relative to the bins, because a wide bin on a shallow fold
# gains or loses by a few percent with that phase.
#
# The second table is the loss when only some of the folds run, which is what the
# search did below maxdecim*lofreq before 2026-12-02 (the AJ referee's bug).

using CoherentSearch, Printf, Statistics
const H=60
p=SearchParams(nharms=H,decimations=decimation_set(H,6))
full=Dict(k=>boxcar_widths(2*(H÷k)) for k in 1:6)
pr=Dict(k=>ladder_boxcar_widths(2*(H÷k),k,p) for k in 1:6)
println("pairs ",sum(length,values(pr))," of ",sum(length,values(full)))
println("scan work ",sum(2*(H÷k)*length(pr[k]) for k in 1:6)/sum(2*(H÷k)*length(full[k]) for k in 1:6))
D(j,w,n)=sinpi(j*w/n)/sinpi(j/n)
sd=Dict((k,w)=>(Hk=H÷k;n=2Hk; sqrt(2*sum(D(j,w,n)^2 for j in 1:Hk-1)+0.5*D(Hk,w,n)^2)) for k in 1:6 for w in full[k])
function best(a::Vector{ComplexF64},banks)
  b=-Inf
  for k in 1:6
    Hk=H÷k;n=2Hk
    P=[2*sum(real(a[h]*cispi(2h*j/n)) for h in 1:Hk-1)+real(a[Hk]*cispi(j)) for j in 0:n-1]
    C=cumsum(vcat(0.0,P,P))
    for w in banks[k]
      m=maximum(C[j+w]-C[j] for j in 1:n)/sd[(k,w)]
      m>b && (b=m)
    end
  end
  b
end
g(d,h,c=0.0,A=1.0)=A*exp(-2*(pi*(d/2.3548)*h)^2)*cispi(-2h*c)
shapes=Dict(
 "gauss"=>(d,h)->g(d,h),
 "scatt0.5"=>(d,h)->g(d,h)/(1+2im*pi*h*0.5d),
 "scatt1"=>(d,h)->g(d,h)/(1+2im*pi*h*d),
 "scatt2"=>(d,h)->g(d,h)/(1+2im*pi*h*2d),
 "twocomp"=>(d,h)->g(d,h)+g(d,h,1.5d,0.6),
 "interp"=>(d,h)->g(d,h)+g(d,h,0.5,0.4))
duties=exp.(range(log(0.005),log(0.35),length=60))
nphi=16
for s in ("gauss","scatt0.5","scatt1","scatt2","twocomp","interp")
  f=shapes[s]; out=Float64[]
  wd=Float64[]
  for d in duties
    r=Float64[]; F=Float64[];Q=Float64[]
    for i in 0:nphi-1
      phi=(i+0.5)/nphi/20   # sub-bin phase over the widest (20-bin) bin
      a=ComplexF64[f(d,h)*cispi(-2h*phi) for h in 1:H]
      push!(F,best(a,full)); push!(Q,best(a,pr))
    end
    push!(out,1-mean(Q)/mean(F)); push!(wd,maximum(1 .- Q./F))
  end
  i=argmax(out)
  @printf("%-9s mean loss %.2f%%  max (phase-avg) %.2f%% at duty %.3f; worst single phase %.2f%%\n",s,100mean(out),100out[i],duties[i],100maximum(wd))
end

function bestk(a,banks,ks)
  b=-Inf
  for k in ks
    Hk=H÷k;n=2Hk
    P=[2*sum(real(a[h]*cispi(2h*j/n)) for h in 1:Hk-1)+real(a[Hk]*cispi(j)) for j in 0:n-1]
    C=cumsum(vcat(0.0,P,P))
    for w in banks[k]; b=max(b,maximum(C[j+w]-C[j] for j in 1:n)/sd[(k,w)]); end
  end; b end
println("\nGaussian pulses, S/N lost (%) when only these folds run:")
for d in (0.05,0.08,0.10,0.15,0.20)
  row=Float64[]
  for (kp,kf) in ((1:1,1:6),(1:2,1:6),(1:4,1:6),(1:6,1:6))
    F=Float64[];Q=Float64[]
    for i in 0:199
      phi=(i+0.5)/200
      a=ComplexF64[g(d,h)*cispi(-2h*phi) for h in 1:H]
      push!(F,bestk(a,full,kf)); push!(Q,bestk(a,pr,kp))
    end
    push!(row,100*(1-mean(Q)/mean(F)))
  end
  @printf("duty %.2f  k=1 %.1f  k=1,2 %.1f  k=1-4 %.1f  all %.2f\n",d,row...)
end
