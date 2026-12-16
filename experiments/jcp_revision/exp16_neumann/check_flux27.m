function folder=check_flux27()
% Independent tests of the real-energy, constant-mass current. This entry
% reads three stored endpoints; it runs no self-consistent iteration.
p=config17; d=rtd_device(p.ef(1)); u=zeros(size(d.x));
flat=d; flat.VR_intal(:)=0; flat.VL_intal(:)=0;
E=d.ev*[.00017;.004;.017;.035;.076;.1107;.23;.397;.5;.91];
uniform=max(abs(transmission27(flat,u,E)-1));
assert(uniform<1e-10);
% A sharp step exactly at x=0: the interior is the right medium, including
% the one-sided potential of the first cell at the left contact.
stepError=0;
for shift=d.ev*[-.07 .035]
    v=u; v(2:end)=shift;
    step=flat; step.VR_intal(1)=shift;
    T=transmission27(step,v,E);
    mask=E>shift; a=sqrt(E(mask)); b=sqrt(E(mask)-shift);
    exact=4*a.*b./(a+b).^2;
    assert(all(T(~mask)==0));
    stepError=max(stepError,max(abs(T(mask)-exact)));
end
assert(stepError<1e-10 && transmission27(step,v,0)==0);
zero=flux27(d,u,0);
assert(zero.J==0 && zero.Jhalf==0 && zero.current_ok);
M=table;
for job=["TMM","UNet_50","FNO_50"]
    stage="core"; route="pure";
    if job=="TMM", route="tmm"; elseif job=="UNet_50", stage="variants"; end
    src=fullfile(p.data,'mixed',stage,job+"__aa_aitken__"+route,'c0_b120.mat');
    s=load(src,'a','job'); state=s.a;
    assert(s.job==job && state.ok && state.ef==d.E_f && state.V==.12);
    V=state.V; U=state.U; v=U-U(1);
    assert(isequal(v,state.endpoint.v));
    if job=="UNet_50", assert(v(end)>0); else, assert(v(end)<0); end
    e=d.ev*([.00073 .00197 .00951 .01443 .0288 .05793 .10787 .21709 .31157 .539 .983]') ;
    open=e>v(end); T=transmission27(d,v,e);
    assert(all(T(~open)==0));
    R=reflection(d,v,e);
    balance=max(abs(R+T-1));
    [~,ar]=rtd_wave(d,v,e(open)-v(end),true,false);
    reciprocity=max(abs(T(open)-ar.*sqrt(e(open)./(e(open)-v(end)))));
    assert(balance<1e-8 && reciprocity<1e-8,'Check flux conservation or reciprocity for %s',job);
    z=flux27(d,U,V);
    coarse=flux27(d,U,V,40000);
    assert(z.J>0 && abs(z.Jhalf-coarse.J)<=1e-11*abs(coarse.J));
    M=[M;table(job,z.right_eV,state.endpoint.J,z.J,z.Jhalf,z.current_gap,z.current_ok,z.T_max,...
        balance,reciprocity,'VariableNames',{'job','vR_eV','legacy_Acm2','J','J40','current_gap',...
        'current_ok','T_max','flux_defect','reciprocity_defect'})]; %#ok<AGROW>
end
disp(M);
folder=fullfile(p.root,'run09',"check_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(folder)); mkdir(folder);
writetable(M,fullfile(folder,'diagnostics.csv'));
src=struct;
for id=["rtd_device","rtd_wave","transport_frame","transmission27","flux27","check_flux27"]
    src.(id)=fileread(which(id));
end
save16(char(fullfile(folder,'complete.mat')),struct('M',M,'src',src,'uniform',uniform,...
    'stepError',stepError,'time',datetime('now')));
fprintf('FLUX_CHECK_COMPLETE %s\n',folder);
end

function R=reflection(d,v,E)
% Independent Fresnel recursion (local reflected/incident amplitudes),
% with only decaying propagation factors in classically forbidden cells.
w=.5*(d.VR_intal(1:end-1)+v(1:end-1)+d.VL_intal(2:end)+v(2:end));
k=sqrt(d.kin*(E-[0;w;v(end)].'));
assert(all(abs(k)>1e-12,'all'),'Choose test energies off the layer thresholds');
r=zeros(size(E));
for j=size(k,2)-1:-1:1
    edge=(k(:,j)-k(:,j+1))./(k(:,j)+k(:,j+1));
    r=(edge+r)./(1+edge.*r);
    if j>1, r=r.*exp(2i*d.delta_x*k(:,j)); end
end
R=abs(r).^2;
end
