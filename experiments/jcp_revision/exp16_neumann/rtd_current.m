function [J,Jhalf] = rtd_current(d,U,bias,N)
% Bias fixes the reservoir splitting, not the self-consistent band-edge drop.
if nargin<4, N=80000; end
[v,mu,muR]=transport_frame(d,U,bias);
assert(v(1)==0 && mod(N,2)==0);
delta=d.E_max/N;
y=zeros(N,1);
for j=1:4000:N
    idx=(j:min(j+3999,N))';
    E=delta*idx;
    f=log(1+exp((mu-E)/d.kt))-log(1+exp((muR-E)/d.kt));
    [~,T]=rtd_wave(d,v,E,false,false);
    y(idx)=real(delta*(f.*T));
end
y(end)=y(end)/2;
scale=1e10*d.ev*d.m1*d.kt/(2*pi^2*d.h_bar^3);
J=scale*sum(y);
Jhalf=2*scale*sum(y(2:2:end));
assert(isfinite(J) && isfinite(Jhalf));
end
