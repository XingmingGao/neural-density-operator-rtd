function out=flux27(d,U,V,N)
% Postprocess a stored absolute terminal potential. The occupation energies
% shift with the absolute left contact, not just with the profile U-U(1).
if nargin<4, N=80000; end
assert(isscalar(N) && N>=2 && mod(N,2)==0 && iscolumn(U) && isreal(U));
assert(isscalar(V) && isfinite(V) && V>=0 && d.q==d.ev);
[v,muL,muR]=transport_frame(d,U,V);
dE=real(d.E_max)/N;
assert(dE>0);
% The lower endpoint is a zero-incident-flux channel. Use the same real
% grid for the nested composite trapezoid rules, including the upper edge.
y=zeros(N,1); peak=NaN;
if V>0
    peak=0;
    for j=1:4000:N
        idx=(j:min(j+3999,N))';
        E=dE*idx;
        T=transmission27(d,v,E);
        peak=max(peak,max(T));
        y(idx)=T.*(log1p(exp((muL-E)/d.kt))-log1p(exp((muR-E)/d.kt)));
    end
end
y(end)=y(end)/2;
% Input units: 10^-19 J, 10^-31 kg and 10^-34 J s; output A/cm^2.
pref=1e10*d.q*d.m1*d.kt/(2*pi^2*d.h_bar^3);
J=pref*dE*sum(y);
Jhalf=pref*(2*dE)*sum(y(2:2:end));
assert(all(isfinite([J Jhalf])) && J>=0 && Jhalf>=0);
gap=abs(J-Jhalf)/max(abs(J),1e-12);
if V==0, gap=abs(J); end
out=struct('J',J,'Jhalf',Jhalf,'intervals',N,'current_gap',gap,...
    'current_ok',gap<1e-4 && (V==0 || J>0),'T_max',peak,'right_eV',v(end)/d.ev,...
    'left_eV',U(1)/d.ev,'V',V);
end
