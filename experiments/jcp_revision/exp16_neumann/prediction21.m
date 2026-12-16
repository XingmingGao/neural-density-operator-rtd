function [row,z]=prediction21(d,V,a,r,model,st)
% The two residuals need not vanish. Keep shape error separate from absolute
% error. Treat mesh changes explicitly rather than differentiating through them.
z=struct;
row=table;
for name=["ref_n_rel","ref_D_rel","ref_raw_neg","ref_raw_zero","end_raw_neg",...
        "end_raw_zero","rho_hat","rho_hat_stopped","norm2_hat","same_state_n_rel",...
        "fixed_vs_fresh","fresh_vs_refined","fixed_gap","adaptive_gap","shape_fixed_gap",...
        "shape_adaptive_gap","drop_reference_gap","predicted_norm","observed_norm",...
        "cosine","shape_cosine","slow","U_rel","left_gap_eV","output_replay","end_r","end_net"]
    row.(name)=NaN;
end
if r.row.ok
    t=r.z;
    [nr,Dr,raw]=network_jac21(model,d,r.U,V,st);
    row.ref_raw_neg=nnz(raw<0); row.ref_raw_zero=nnz(raw==0);
    row.ref_n_rel=norm(nr-t.n)/norm(t.n);
    row.ref_D_rel=norm(Dr-t.D,2)/norm(t.D,2);
    z.nr=nr; z.Dr=Dr;
end
if ~a.ok, return; end
U=a.U;
[nh,Dh,raw]=network_jac21(model,d,U,V,st);
row.output_replay=norm(nh-a.n)/norm(a.n);
assert(row.output_replay<1e-6,'Stored neural density differs from inference');
row.end_raw_neg=nnz(raw<0); row.end_raw_zero=nnz(raw==0);
z.hat=linear21(d,U,a.n,Dh);
row.rho_hat=z.hat.rho; row.rho_hat_stopped=z.hat.rho_stopped;
row.norm2_hat=z.hat.norm2; row.end_r=z.hat.r; row.end_net=z.hat.net;
assert(row.end_r<1e-6 && abs(row.end_net)<1e-5);
fresh=rtd_density(d,U,V,2); dense=rtd_density(d,U,V,3);
row.same_state_n_rel=norm(a.n-dense)/norm(dense);
row.fresh_vs_refined=norm(fresh-dense)/norm(dense);
z.fresh=fresh; z.dense=dense;
if ~r.row.ok, return; end
e=U-r.U; ev=e-e(1);
frozen=frozen21(d,U,V,t.mesh);
row.fixed_vs_fresh=norm(frozen-fresh)/norm(fresh);
v0=r.U-r.U(1);
row.U_rel=norm(ev)/norm(v0); row.left_gap_eV=abs(e(1))/d.ev;
rhs=z.hat.R-t.R;
z.rhs_fixed=rhs-d.q^2*(a.n-frozen);
z.rhs_adaptive=rhs-d.q^2*(a.n-fresh);
[~,~,~,R]=rtd_step(d,U,frozen,"N");
assert(norm(R-t.R-z.rhs_fixed,inf)<1e-10);
[~,~,~,R]=rtd_step(d,U,fresh,"N");
assert(norm(R-t.R-z.rhs_adaptive,inf)<1e-10);
pf=t.J\z.rhs_fixed; pa=t.J\z.rhs_adaptive;
p0=t.J\(z.rhs_adaptive+t.R);
z.frozen=frozen; z.e=e; z.pf=pf; z.pa=pa; z.p0=p0;
row.fixed_gap=norm(pf-e)/norm(e); row.adaptive_gap=norm(pa-e)/norm(e);
row.shape_fixed_gap=norm(pf-pf(1)-ev)/norm(ev);
row.shape_adaptive_gap=norm(pa-pa(1)-ev)/norm(ev);
row.drop_reference_gap=norm(p0-e)/norm(e);
row.observed_norm=norm(e); row.predicted_norm=norm(pa);
row.cosine=(pa'*e)/(norm(pa)*norm(e));
row.shape_cosine=((pa-pa(1))'*ev)/(norm(pa-pa(1))*norm(ev));
row.slow=norm(t.P*e)/norm(e);
end
