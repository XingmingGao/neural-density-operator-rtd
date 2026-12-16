function d = rtd_device(ef)
% ef is in units of 10^(-19) J. Contact calibration is inherited from stage 2.
bc=1;
cfg=struct('LengthNm',135,'BarrierHeight',.3);
d=build_stage2_refined_device(bc,ef,cfg);
d.E_max=(1+1i*1e-10)*d.ev;
d.kt=d.K_B*d.T;
d.kin=2*d.m1/d.h_bar^2;
d.w=ones(size(d.x)); d.w([1,end])=.5;

d.NX([d.JJ1 d.JJ2])=.5005*d.F0;
assert(abs(d.delta_x*d.w'*d.NX/d.F0-100.035)<1e-10);
d.avg=true; d.curve=ef;
d.ramp=min(1,max(0,(d.x-50-d.delta_x)/(35-d.delta_x)));
end
