function [P,T] = rtd_wave(d,v,E,right,needP)
% Constant-mass TMM in (psi,psi') variables. E = incident kinetic energy.
assert(v(1)==0 && all(d.m==d.m1));
E=E(:);
cellU=.5*(d.VR_intal(1:end-1)+v(1:end-1)+d.VL_intal(2:end)+v(2:end));
kin=d.kin;
if right
    Et=E+v(end); kout=sqrt(kin*Et); order=1:d.J;
else
    Et=E; kout=sqrt(kin*(Et-v(end))); order=d.J:-1:1;
end
psi=ones(size(E)); grad=1i*kout;
P=[];
if needP
    P=zeros(numel(E),d.J+1);
    if right, P(:,1)=1; else, P(:,end)=1; end
end
for j=order
    z=kin*(Et-cellU(j));
    h=sqrt(z);
    a=exp(1i*d.delta_x*h);
    b=1./a;
    C=(a+b)/2;
    S=(a-b)./(2i*h);
    S(abs(h)<1e-9)=d.delta_x;
    prev=psi;
    psi=C.*psi-S.*grad;
    grad=z.*S.*prev+C.*grad;
    if needP, P(:,j+right)=abs(psi).^2; end
end
inc=1i*sqrt(kin*E);
amp=2*inc./(inc.*psi+grad);
if needP, P=P.*abs(amp).^2; end
% The legacy transmission coefficient uses a plane wave referred to x=0.
T=abs(amp.*exp(-1i*kout*d.x(end))).^2;
end
