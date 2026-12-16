function d=grid18(ef)
% The contact calibration and physical device must not change on refinement.
a=rtd_device(ef);
d=build_stage2_refined_device(2,ef,struct('LengthNm',135,'BarrierHeight',.3));
for key=["F0","E_max","kt","kin","avg","curve"]
    d.(key)=a.(key);
end
d.w=ones(size(d.x)); d.w([1 end])=.5;
d.NX(:)=d.F0;
d.NX(d.JJ1+1:d.JJ2-1)=.001*d.F0;
d.NX([d.JJ1 d.JJ2])=.5005*d.F0;
d.ramp=min(1,max(0,(d.x-50-d.delta_x)/(35-d.delta_x)));
assert(isequal(d.x(1:2:end),a.x) && isequal(d.NX(1:2:end),a.NX));
assert(abs(d.delta_x*d.w'*d.NX/d.F0-100.035)<1e-10);
assert(isequal(d.VR_intal(1:2:end),a.VR_intal) && isequal(d.VL_intal(1:2:end),a.VL_intal));
end
