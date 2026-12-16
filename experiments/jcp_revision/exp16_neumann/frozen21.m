function n=frozen21(d,U,V,mesh)
% Mesh contains normalized incident wavenumbers, not occupations. When U(1)
% or U(end) changes, both the contact energies and the wave functions move.
[v,muL,muR]=transport_frame(d,U,V);
n=zeros(size(U)); pref=sqrt(d.kin*d.E_max)*d.m1*d.kt/(2*pi^2*d.h_bar^2);
for right=[false true]
    m=mesh{1+right}; E=d.E_max*m(:,1).^2;
    mu=muL; if right, mu=muR-v(end); end
    P=rtd_wave(d,v,E,right,true);
    w=m(:,2).*real(pref*log(1+exp((mu-E)/d.kt)));
    n=n+P.'*w;
end
assert(all(isfinite(n)) && all(n>=0));
end
