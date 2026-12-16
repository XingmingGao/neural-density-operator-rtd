function b=fixed17(d,a,K)
% Every K begins at the same converged surrogate potential. Never feeds back
% into continuation. Additional TMM certificate is timed separately.
assert(a.route=="pure" && ismember(K,0:3));
b=struct('K',K,'V',a.V,'status',"no_surrogate",'steps',0,'seconds',0,...
    'cert_s',0,'cert_calls',0,'r',NaN,'net',NaN,'strict',false,'U',[],'endpoint',[]);
if ~a.ok, return; end
U=a.U; H=[]; b.status="out_of_domain"; timer=tic;
for i=1:K
    n=rtd_density(d,U,a.V,2);
    du=rtd_step(d,U,n,"N"); [U,H]=mix17(U,du,H,a.rule,i-1); b.steps=i;
    if any(~isfinite(U)) || max(abs(U))>1.5*d.ev || abs(U(end)-U(1))>=real(d.E_max)
        b.seconds=toc(timer); return
    end
end
if K>0, b.seconds=toc(timer); end
timer=tic;
n=rtd_density(d,U,a.V,3);
[~,b.r,b.net]=rtd_step(d,U,n,"N");
b.cert_s=toc(timer); b.cert_calls=1;
b.strict=b.r<1e-6 && abs(b.net)<1e-5;
b.status="fixed_budget"; b.U=U; b.endpoint=endpoint16(d,U,a.V);
end
